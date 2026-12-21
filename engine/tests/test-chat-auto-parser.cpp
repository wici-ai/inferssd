#include "chat-auto-parser-helpers.h"
#include "chat-auto-parser.h"
#include "chat-peg-parser.h"
#include "chat.h"
#include "common.h"
#include "gguf.h"
#include "llama.h"
#include "peg-parser.h"
#include "testing.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

using namespace autoparser;

static void test_calculate_diff_split_basic(testing & t);
static void test_calculate_diff_split_identical(testing & t);
static void test_calculate_diff_split_common_prefix(testing & t);
static void test_calculate_diff_split_common_suffix(testing & t);
static void test_calculate_diff_split_common_both(testing & t);
static void test_calculate_diff_split_empty_cases(testing & t);
static void test_calculate_diff_split_no_common(testing & t);
static void test_calculate_diff_split_single_char(testing & t);
static void test_calculate_diff_split_overlaps(testing & t);
static void test_calculate_diff_split_tag_boundaries(testing & t);
static void test_calculate_diff_split_generation_prompt(testing & t);
static void test_calculate_diff_split(testing & t);

static void test_until_common_prefix_basic(testing & t);
static void test_until_common_prefix(testing & t);

static void test_after_common_suffix_basic(testing & t);
static void test_after_common_suffix(testing & t);

static void test_analyze_tool_call_pure_json(testing & t);
static void test_analyze_tool_call_function_name_markers(testing & t);
static void test_analyze_tool_call_full_markers(testing & t);
static void test_analyze_tool_call_edge_cases(testing & t);

static void test_compare_variants_basic(testing & t);
static void test_compare_variants_messages_modifier(testing & t);
static void test_compare_variants_tools_modifier(testing & t);
static void test_compare_variants_both_modifiers(testing & t);
static void test_compare_variants_template_failure(testing & t);
static void test_compare_variants_identity(testing & t);
static void test_compare_variants(testing & t);

// Seed-OSS template tool calling analysis tests
static void test_seed_oss_tool_analysis(testing & t);
static void test_seed_oss_tool_presence(testing & t);
static void test_seed_oss_call_count(testing & t);
static void test_seed_oss_function_names(testing & t);
static void test_seed_oss_argument_count(testing & t);
static void test_seed_oss_args_presence(testing & t);
static void test_seed_oss_tool_with_reasoning(testing & t);

// Nemotron template analysis tests
static void test_nemotron_analysis(testing & t);
static void test_nemotron_reasoning_detection(testing & t);
static void test_nemotron_tool_format(testing & t);

// CohereForAI template analysis tests
static void test_cohere_reasoning_detection(testing & t);
static void test_cohere_analysis(testing & t);

// SmolLM3 template analysis tests
static void test_smollm3_analysis(testing & t);

// Marker separation
static void test_marker_separation(testing & t);

// standard_json_tools format tests
static void test_standard_json_tools_formats(testing & t);
static void test_standard_json_tools_openai(testing & t);
static void test_standard_json_tools_cohere(testing & t);
static void test_standard_json_tools_function_key(testing & t);

// normalize_quotes_to_json tests
static void test_normalize_quotes_to_json(testing & t);
static void test_normalize_quotes_with_embedded_quotes(testing & t);

// TAG_WITH_TAGGED argument parsing tests
static void test_tagged_args_with_embedded_quotes(testing & t);

// Inline synthetic control-token template with selectattr/unique tool-call grouping
static void test_ctrl_token_tool_calls_analysis(testing & t);

int main(int argc, char * argv[]) {
    testing t(std::cout);
    t.verbose = true;

    // usage: test-chat-auto-parser-helpers [filter_regex]

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    llama_backend_init();

    t.test("diff_split", test_calculate_diff_split);
    t.test("common_prefix", test_until_common_prefix);
    t.test("common_suffix", test_after_common_suffix);
    t.test("compare_variants", test_compare_variants);
    t.test("segments", test_marker_separation);
    t.test("seed_oss_diffs", test_seed_oss_tool_analysis);
    t.test("cohere", test_cohere_analysis);
    t.test("nemotron", test_nemotron_analysis);
    t.test("smollm3", test_smollm3_analysis);
    t.test("standard_json_tools", test_standard_json_tools_formats);
    t.test("normalize_quotes_to_json", test_normalize_quotes_to_json);
    t.test("tagged_args_embedded_quotes", test_tagged_args_with_embedded_quotes);
    t.test("ctrl_token_tool_calls", test_ctrl_token_tool_calls_analysis);

    const int rc = t.summary();
    llama_backend_free();
    return rc;
}

static void test_marker_separation(testing & t) {
    auto single_square_marker = segmentize_markers("pre_marker[marker]post_marker");
    auto single_diag_marker = segmentize_markers("pre_marker<marker>post_marker");
    auto paired_markers = segmentize_markers("<hello>world</hello>");
    auto double_different_markers = segmentize_markers("<hello>[hello]<world>[world]");
    auto in_between = segmentize_markers("im<blue>daba<dee>da[hey]");

    t.test("single_square_marker", [&] (testing & t) {
        t.assert_equal("first is text", segment_type::TEXT, single_square_marker[0].type);
        t.assert_equal("second is marker", segment_type::MARKER, single_square_marker[1].type);
        t.assert_equal("last is text", segment_type::TEXT, single_square_marker[2].type);

        t.assert_equal("first is 'pre_marker'", "pre_marker", single_square_marker[0].value);
        t.assert_equal("second is '[marker]'", "[marker]", single_square_marker[1].value);
        t.assert_equal("last is 'post_marker'", "post_marker", single_square_marker[2].value);
    });

    t.test("single_diagonal_marker", [&] (testing & t) {
        t.assert_equal("first is text", segment_type::TEXT, single_diag_marker[0].type);
        t.assert_equal("second is marker", segment_type::MARKER, single_diag_marker[1].type);
        t.assert_equal("last is text", segment_type::TEXT, single_diag_marker[2].type);

        t.assert_equal("first is 'pre_marker'", "pre_marker", single_diag_marker[0].value);
        t.assert_equal("second is '<marker>'", "<marker>", single_diag_marker[1].value);
        t.assert_equal("last is 'post_marker'", "post_marker", single_diag_marker[2].value);
    });

    t.test("paired_markers", [&] (testing & t) {
        t.assert_equal("first is marker", segment_type::MARKER, paired_markers[0].type);
        t.assert_equal("second is text", segment_type::TEXT, paired_markers[1].type);
        t.assert_equal("third is marker", segment_type::MARKER, paired_markers[2].type);

        t.assert_equal("first is '<hello>'", "<hello>", paired_markers[0].value);
        t.assert_equal("second is 'world'", "world", paired_markers[1].value);
        t.assert_equal("third is '</hello>'", "</hello>", paired_markers[2].value);
    });

    t.test("double_different_markers", [&] (testing & t) {
        t.assert_equal("first is marker", segment_type::MARKER, double_different_markers[0].type);
        t.assert_equal("second is marker", segment_type::MARKER, double_different_markers[1].type);
        t.assert_equal("third is marker", segment_type::MARKER, double_different_markers[2].type);
        t.assert_equal("fourth is marker", segment_type::MARKER, double_different_markers[3].type);

        t.assert_equal("first is '<hello>'", "<hello>", double_different_markers[0].value);
        t.assert_equal("second is '[hello]'", "[hello]", double_different_markers[1].value);
        t.assert_equal("third is '<world>'", "<world>", double_different_markers[2].value);
        t.assert_equal("fourth is '[world]'", "[world]", double_different_markers[3].value);
    });

    t.test("in_between", [&] (testing & t) {
        t.assert_equal("first is text", segment_type::TEXT, in_between[0].type);
        t.assert_equal("second is marker", segment_type::MARKER, in_between[1].type);
        t.assert_equal("third is text", segment_type::TEXT, in_between[2].type);
        t.assert_equal("fourth is marker", segment_type::MARKER, in_between[3].type);
        t.assert_equal("fifth is text", segment_type::TEXT, in_between[4].type);
        t.assert_equal("sixth is marker", segment_type::MARKER, in_between[5].type);

        t.assert_equal("first is 'im'", "im", in_between[0].value);
        t.assert_equal("second is '<blue>'", "<blue>", in_between[1].value);
        t.assert_equal("third is 'daba'", "daba", in_between[2].value);
        t.assert_equal("fourth is '<dee>'", "<dee>", in_between[3].value);
        t.assert_equal("fifth is 'da'", "da", in_between[4].value);
        t.assert_equal("sixth is '[hey]'", "[hey]", in_between[5].value);
    });
}

static void test_calculate_diff_split(testing & t) {
    t.test("calculate_diff_split basic", test_calculate_diff_split_basic);
    t.test("calculate_diff_split identical", test_calculate_diff_split_identical);
    t.test("calculate_diff_split common prefix", test_calculate_diff_split_common_prefix);
    t.test("calculate_diff_split common suffix", test_calculate_diff_split_common_suffix);
    t.test("calculate_diff_split common both", test_calculate_diff_split_common_both);
    t.test("calculate_diff_split empty cases", test_calculate_diff_split_empty_cases);
    t.test("calculate_diff_split no common", test_calculate_diff_split_no_common);
    t.test("calculate_diff_split single char", test_calculate_diff_split_single_char);
    t.test("calculate_diff_split overlaps", test_calculate_diff_split_overlaps);
    t.test("calculate_diff_split tag boundaries", test_calculate_diff_split_tag_boundaries);
    t.test("calculate_diff_split generation prompt", test_calculate_diff_split_generation_prompt);
}

static void test_calculate_diff_split_basic(testing & t) {
    diff_split result = calculate_diff_split("hello world", "hello test");
    t.assert_equal("prefix should be 'hello '", "hello ", result.prefix);
    t.assert_equal("left should be 'world'", "world", result.left);
    t.assert_equal("right should be 'test'", "test", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("abc", "xyz");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be 'abc'", "abc", result.left);
    t.assert_equal("right should be 'xyz'", "xyz", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("prefixA suffix", "prefixB suffix");
    t.assert_equal("prefix should be 'prefix'", "prefix", result.prefix);
    t.assert_equal("left should be 'A'", "A", result.left);
    t.assert_equal("right should be 'B'", "B", result.right);
    t.assert_equal("suffix should be ' suffix'", " suffix", result.suffix);
}

static void test_calculate_diff_split_identical(testing & t) {
    diff_split result = calculate_diff_split("hello", "hello");
    t.assert_equal("prefix should be 'hello'", "hello", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be empty", "", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("", "");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be empty", "", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("a", "a");
    t.assert_equal("prefix should be 'a'", "a", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be empty", "", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("<row><row><row><your><boat><gently>", "<row><row><row><your><boat><gently>");
    t.assert_equal("prefix should be '<row><row><row><your><boat><gently>'", "<row><row><row><your><boat><gently>", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be empty", "", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);
}

static void test_calculate_diff_split_common_prefix(testing & t) {
    diff_split result = calculate_diff_split("abcdef", "abcxyz");
    t.assert_equal("prefix should be 'abc'", "abc", result.prefix);
    t.assert_equal("left should be 'def'", "def", result.left);
    t.assert_equal("right should be 'xyz'", "xyz", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("same", "sameagain");
    t.assert_equal("prefix should be 'same'", "same", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be 'again'", "again", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("test", "testing");
    t.assert_equal("prefix should be 'test'", "test", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be 'ing'", "ing", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);
}

static void test_calculate_diff_split_common_suffix(testing & t) {
    diff_split result = calculate_diff_split("123end", "456end");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be '123'", "123", result.left);
    t.assert_equal("right should be '456'", "456", result.right);
    t.assert_equal("suffix should be 'end'", "end", result.suffix);

    result = calculate_diff_split("start", "end");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be 'start'", "start", result.left);
    t.assert_equal("right should be 'end'", "end", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("abcsuffix", "xyzsuffix");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be 'abc'", "abc", result.left);
    t.assert_equal("right should be 'xyz'", "xyz", result.right);
    t.assert_equal("suffix should be 'suffix'", "suffix", result.suffix);
}

static void test_calculate_diff_split_common_both(testing & t) {
    diff_split result = calculate_diff_split("helloXworld", "helloYworld");
    t.assert_equal("prefix should be 'hello'", "hello", result.prefix);
    t.assert_equal("left should be 'X'", "X", result.left);
    t.assert_equal("right should be 'Y'", "Y", result.right);
    t.assert_equal("suffix should be 'world'", "world", result.suffix);

    result = calculate_diff_split("ABCmiddleXYZ", "ABCdifferentXYZ");
    t.assert_equal("prefix should be 'ABC'", "ABC", result.prefix);
    t.assert_equal("left should be 'middle'", "middle", result.left);
    t.assert_equal("right should be 'different'", "different", result.right);
    t.assert_equal("suffix should be 'XYZ'", "XYZ", result.suffix);

    result = calculate_diff_split("startAend", "startBend");
    t.assert_equal("prefix should be 'start'", "start", result.prefix);
    t.assert_equal("left should be 'A'", "A", result.left);
    t.assert_equal("right should be 'B'", "B", result.right);
    t.assert_equal("suffix should be 'end'", "end", result.suffix);

    // Edge case: common prefix and suffix overlap
    result = calculate_diff_split("aa", "ab");
    t.assert_equal("prefix should be 'a'", "a", result.prefix);
    t.assert_equal("left should be 'a'", "a", result.left);
    t.assert_equal("right should be 'b'", "b", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);
}

static void test_calculate_diff_split_empty_cases(testing & t) {
    // Empty left, non-empty right
    diff_split result = calculate_diff_split("", "hello");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be 'hello'", "hello", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    // Non-empty left, empty right
    result = calculate_diff_split("hello", "");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be 'hello'", "hello", result.left);
    t.assert_equal("right should be empty", "", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    // Both empty
    result = calculate_diff_split("", "");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be empty", "", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    // Left single char, empty right
    result = calculate_diff_split("a", "");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be 'a'", "a", result.left);
    t.assert_equal("right should be empty", "", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    // Empty left, right single char
    result = calculate_diff_split("", "a");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be 'a'", "a", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);
}

static void test_calculate_diff_split_no_common(testing & t) {
    diff_split result = calculate_diff_split("abc", "xyz");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be 'abc'", "abc", result.left);
    t.assert_equal("right should be 'xyz'", "xyz", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("left", "right");
    // The algorithm finds "t" as a common suffix since both strings end with 't'
    // This is the algorithm's actual behavior - it finds maximal common suffix
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be 'lef'", "lef", result.left);
    t.assert_equal("right should be 'righ'", "righ", result.right);
    t.assert_equal("suffix should be 't'", "t", result.suffix);

    result = calculate_diff_split("123", "456");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be '123'", "123", result.left);
    t.assert_equal("right should be '456'", "456", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);
}

static void test_calculate_diff_split_single_char(testing & t) {
    diff_split result = calculate_diff_split("a", "b");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be 'a'", "a", result.left);
    t.assert_equal("right should be 'b'", "b", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("a", "a");
    t.assert_equal("prefix should be 'a'", "a", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be empty", "", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("a", "ab");
    t.assert_equal("prefix should be 'a'", "a", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be 'b'", "b", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("ab", "a");
    t.assert_equal("prefix should be 'a'", "a", result.prefix);
    t.assert_equal("left should be 'b'", "b", result.left);
    t.assert_equal("right should be empty", "", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);
}

static void test_calculate_diff_split_overlaps(testing & t) {
    // One string is substring of another
    diff_split result = calculate_diff_split("test", "testing");
    t.assert_equal("prefix should be 'test'", "test", result.prefix);
    t.assert_equal("left should be empty", "", result.left);
    t.assert_equal("right should be 'ing'", "ing", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    result = calculate_diff_split("testing", "test");
    t.assert_equal("prefix should be 'test'", "test", result.prefix);
    t.assert_equal("left should be 'ing'", "ing", result.left);
    t.assert_equal("right should be empty", "", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    // Similar strings with one extra char at start
    result = calculate_diff_split("Xtest", "Ytest");
    // The algorithm finds "test" as a common suffix since both strings end with "test"
    // This is the algorithm's actual behavior - it finds maximal common suffix
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be 'X'", "X", result.left);
    t.assert_equal("right should be 'Y'", "Y", result.right);
    t.assert_equal("suffix should be 'test'", "test", result.suffix);

    // Similar strings with one extra char at end
    result = calculate_diff_split("testX", "testY");
    t.assert_equal("prefix should be 'test'", "test", result.prefix);
    t.assert_equal("left should be 'X'", "X", result.left);
    t.assert_equal("right should be 'Y'", "Y", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    // Strings that are reverses
    result = calculate_diff_split("abc", "cba");
    t.assert_equal("prefix should be empty", "", result.prefix);
    t.assert_equal("left should be 'abc'", "abc", result.left);
    t.assert_equal("right should be 'cba'", "cba", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);
}

static void test_calculate_diff_split_tag_boundaries(testing & t) {
    // Test with unclosed XML tags
    diff_split result = calculate_diff_split("test<tag", "test>content");
    // The fix_tag_boundaries should move incomplete tags appropriately
    t.assert_true("prefix should start with 'test'", result.prefix.find("test") == 0);
    t.assert_true("should handle tag boundaries", result.left != "" || result.right != "" || result.suffix != "");

    // Test with unclosed brackets
    result = calculate_diff_split("test[", "test]value");
    t.assert_true("should handle bracket boundaries", result.left != "" || result.right != "" || result.suffix != "");

    // Test with partial tags on both sides
    result = calculate_diff_split("prefix<tag>", "prefix</tag>suffix");
    // fix_tag_boundaries moves the incomplete '<' from prefix to left/right
    t.assert_equal("prefix should be 'prefix'", "prefix", result.prefix);
    t.assert_equal("left should be '<tag>'", "<tag>", result.left);
    t.assert_equal("right should be '</tag>suffix'", "</tag>suffix", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    // Test with complex nested tags
    result = calculate_diff_split("prefix<div>content</div>", "prefix<div>different</div>");
    // Algorithm finds "ent</div>" as a common suffix because both strings end with it
    // This is the actual algorithm behavior, though not semantically ideal
    t.assert_equal("prefix should be 'prefix<div>'", "prefix<div>", result.prefix);
    t.assert_equal("left should be 'cont'", "cont", result.left);
    t.assert_equal("right should be 'differ'", "differ", result.right);
    t.assert_equal("suffix should be 'ent</div>'", "ent</div>", result.suffix);

    // Test with unclosed angle bracket
    result = calculate_diff_split("Hello <world>", "Hello test");
    t.assert_equal("prefix should be 'Hello '", "Hello ", result.prefix);
    t.assert_true("left should contain '<world>'", result.left.find("<world>") != std::string::npos);
    t.assert_equal("right should be 'test'", "test", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    // Test with unclosed square bracket
    result = calculate_diff_split("test [array]", "test other");
    t.assert_equal("prefix should be 'test '", "test ", result.prefix);
    t.assert_true("left should contain '[array]'", result.left.find("[array]") != std::string::npos);
    t.assert_equal("right should be 'other'", "other", result.right);
    t.assert_equal("suffix should be empty", "", result.suffix);

    // Test empty prefix and suffix with tags
    result = calculate_diff_split("<tag>left</tag>", "<tag>righ</tag>");
    t.assert_equal("prefix should be '<tag>'", "<tag>", result.prefix);
    t.assert_equal("left should be 'left'", "left", result.left);
    t.assert_equal("right should be 'righ'", "righ", result.right);
    t.assert_equal("suffix should be '</tag>'", "</tag>", result.suffix);

    {
        // real case from template tests, simplified
        std::string left  = "PREFIX</think>Sure";
        std::string right = "PREFIX<think>Lemme think</think>Sure";
        result            = calculate_diff_split(left, right);
        t.assert_equal("prefix should be PREFIX", "PREFIX", result.prefix);
        t.assert_equal("suffix should be </think>Sure", "</think>Sure", result.suffix);
        t.assert_equal("left should be empty", "", result.left);
        t.assert_equal("right should be <think>Lemme think", "<think>Lemme think", result.right);
    }

    {
        // Real case: special tokens with |> boundary issue
        // The suffix starts with |> which should be moved to complete <|END_RESPONSE and <|END_ACTION
        std::string prefix    = "SOME_PREFIX";
        std::string suffix    = "|><|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>";
        std::string left_diff = "<|START_RESPONSE|>Let me help you.<|END_RESPONSE";
        std::string right_diff =
            "<|START_THINKING|><|END_THINKING|><|START_ACTION|>[\n"
            "    {\"tool_call_id\": \"0\", \"tool_name\": \"test_function_name\", "
            "\"parameters\": {\"param1\": \"value1\", \"param2\": \"value2\"}}\n"
            "]<|END_ACTION";

        std::string left  = prefix + left_diff + suffix;
        std::string right = prefix + right_diff + suffix;
        result            = calculate_diff_split(left, right);

        t.assert_equal("special token prefix", prefix, result.prefix);
        // The |> should be moved from suffix to complete the tokens
        t.assert_equal("special token left", "<|START_RESPONSE|>Let me help you.<|END_RESPONSE|>", result.left);
        t.assert_true("special token right ends with |>", result.right.find("<|END_ACTION|>") != std::string::npos);
        t.assert_equal("special token suffix", "<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>",
                       result.suffix);
    }
}

static void test_calculate_diff_split_generation_prompt(testing & t) {
    // ChatML thinking template: left is a prefix of right, generation_prompt is the appended part.
    // The trailing \n in left matches the trailing \n in the generation_prompt, causing
    // the suffix matcher to steal it and rotate the diff result.
    {
        // Simplified reproduction: left ends with \n, right = left + "<|im_start|>assistant\n<think>\n"
        std::string left  = "<|im_start|>user\nHello<|im_end|>\n";
        std::string right = left + "<|im_start|>assistant\n<think>\n";
        diff_split result = calculate_diff_split(left, right);
        t.assert_equal("chatml prefix", left, result.prefix);
        t.assert_equal("chatml left", "", result.left);
        t.assert_equal("chatml right should be generation prompt",
                       "<|im_start|>assistant\n<think>\n", result.right);
        t.assert_equal("chatml suffix", "", result.suffix);
    }

    {
        // More realistic: longer conversation ending with tool_response
        std::string common =
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nSearch for files<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nLet me search.\n</think>\n\n"
            "<tool_call>\n<function=search>\n</function>\n</tool_call><|im_end|>\n"
            "<|im_start|>user\n<tool_response>\nNo files found\n</tool_response><|im_end|>\n";
        std::string left  = common;
        std::string right = common + "<|im_start|>assistant\n<think>\n";
        diff_split result = calculate_diff_split(left, right);
        t.assert_equal("tool_response left", "", result.left);
        t.assert_equal("tool_response right should be generation prompt",
                       "<|im_start|>assistant\n<think>\n", result.right);
    }
}

static void test_until_common_prefix(testing & t) {
    t.test("until_common_prefix basic", test_until_common_prefix_basic);
}

static void test_until_common_prefix_basic(testing & t) {
    // Test case from the user request
    std::string result = until_common_prefix("<function name=foo><arg name=bar>", "<arg name=bar>", "<arg name=baz>");
    t.assert_equal("untilCommonPrefix should return '<function name=foo>'", "<function name=foo>", result);

    // Additional test cases to ensure robustness
    // Test with different common prefix lengths
    result = until_common_prefix("prefix<test>suffix", "<test>different", "<test>other");
    t.assert_equal("should return 'prefix'", "prefix", result);

    // Test when common prefix is at the start
    result = until_common_prefix("<common>rest", "<common>left", "<common>right");
    t.assert_equal("should return empty string when common prefix at start", "", result);

    // Test when there's no common prefix
    result = until_common_prefix("something", "left", "right");
    t.assert_equal("should return empty string when no common prefix", "", result);

    // Test with empty strings
    result = until_common_prefix("test", "", "right");
    t.assert_equal("should return empty string when left is empty", "", result);

    // Test with longer common prefix
    result = until_common_prefix("abcXYZ<shared_prefix>rest", "<shared_prefix>left", "<shared_prefix>right");
    t.assert_equal("should return 'abcXYZ'", "abcXYZ", result);
}

static void test_after_common_suffix(testing & t) {
    t.test("after_common_suffix basic", test_after_common_suffix_basic);
}

static void test_after_common_suffix_basic(testing & t) {
    // Test case from the user request
    std::string result = after_common_suffix("<function name=foo><arg name=bar>100</arg></function>",
                                            "<arg name=bar>100</arg>",
                                            "<arg name=baz>535</arg>");
    t.assert_equal("afterCommonSuffix should return '</function>'", "</function>", result);

    // Test when common suffix is at the end
    result = after_common_suffix("rest<common>", "left<common>", "right<common>");
    t.assert_equal("should return empty string when common suffix at end", "", result);

    // Test with empty strings
    result = after_common_suffix("test", "left", "");
    t.assert_equal("should return empty string when right is empty", "", result);

    // Test case with XML-like structure similar to the main example
    result = after_common_suffix("<outer><inner>value</inner></outer>",
                                "<inner>value</inner>",
                                "<inner>different</inner>");
    t.assert_equal("should return '</outer>'", "</outer>", result);

    // Test with longer common suffix appearing at the end of full
    result = after_common_suffix("prefix<shared>rest</shared>", "prefix<shared>left</shared>", "prefix<shared>right</shared>");
    t.assert_equal("should return '' when common suffix is at end of full", "", result);

    // Test with common suffix appearing in middle but not at end
    result = after_common_suffix("<tag>content</tag><extra>", "<tag>value</tag>", "<tag>other</tag>");
    t.assert_equal("should return '<extra>' when common suffix appears before end", "<extra>", result);

    // Test with multi-character common suffix at the very end of full
    result = after_common_suffix("start<middle>end</middle>", "prefix<middle>left</middle>", "prefix<middle>right</middle>");
    t.assert_equal("should return '' when common suffix </middle> is at end of full", "", result);
}

static void test_compare_variants(testing & t) {
    t.test("compare_variants basic", test_compare_variants_basic);
    t.test("compare_variants messages modifier", test_compare_variants_messages_modifier);
    t.test("compare_variants tools modifier", test_compare_variants_tools_modifier);
    t.test("compare_variants both modifiers", test_compare_variants_both_modifiers);
    t.test("compare_variants template failure", test_compare_variants_template_failure);
    t.test("compare_variants identity", test_compare_variants_identity);
}

static void test_compare_variants_basic(testing & t) {
    // Create a simple template that just echoes messages
    common_chat_template tmpl("{{ messages[0]['content'] }}", "", "");

    template_params params;
    params.messages = json::array({
        json {{"role", "user"}, {"content", "Hello"}}
    });

    auto modifier = [](template_params & p) {
        p.messages[0]["content"] = "World";
    };

    auto result = ::compare_variants(tmpl, params, modifier);

    if (!t.assert_true("result should have value", result.has_value())) {
        return;
    }
    // The template might not output anything if messages is empty or format is different
    // Check that we get a valid result
    t.assert_true("prefix or left should have content", !result->diff.prefix.empty() || !result->diff.left.empty());
}

static void test_compare_variants_messages_modifier(testing & t) {
    // Test with messages modifier only
    common_chat_template tmpl("{% for message in messages %}{{ message['role'] }}:{{ message['content'] }}{% endfor %}", "", "");

    template_params params;
    params.messages = json::array({
        json {{"role", "user"}, {"content", "A"}}
    });

    auto modifier = [](template_params & p) {
        p.messages[0]["content"] = "B";
    };

    std::optional<compare_variants_result> result = ::compare_variants(tmpl, params, modifier);

    if (!t.assert_true("result should have value", result.has_value())) {
        return;
    }
    t.assert_equal("left should be 'A'", "A", result->diff.left);
    t.assert_equal("right should be 'B'", "B", result->diff.right);
}

static void test_compare_variants_tools_modifier(testing & t) {
    // Test with tools modifier only
    common_chat_template tmpl(
        "{% for tool in tools %}{{ tool['name'] }}{% endfor %}", "", "");

    template_params params;
    params.tools = json::array({
        json {{"name", "foo"}}
    });

    auto modifier = [](template_params & p) {
        p.tools[0]["name"] = "bar";
    };

    auto result = ::compare_variants(tmpl, params, modifier);

    if (!t.assert_true("result should have value", result.has_value())) {
        return;
    }
    t.assert_equal("left should be 'foo'", "foo", result->diff.left);
    t.assert_equal("right should be 'bar'", "bar", result->diff.right);
}

static void test_compare_variants_both_modifiers(testing & t) {
    // Test with both messages and tools modifiers using the for loop approach
    common_chat_template tmpl(
        "{% for message in messages %}{{ message['role'] }}:{{ message['content'] }}{% endfor %}", "", "");

    template_params params;
    params.messages = json::array({
        json {{"role", "user"}, {"content", "A"}}
    });

    auto modifier = [](template_params & p) {
        p.messages[0]["content"] = "B";
        p.messages[0]["role"] = "newuser";
    };

    auto result = ::compare_variants(tmpl, params, modifier);

    if (!t.assert_true("result should have value", result.has_value())) {
        return;
    }
    t.assert_equal("left should be 'user:A'", "user:A", result->diff.left);
    t.assert_equal("right should be 'newuser:B'", "newuser:B", result->diff.right);
}

static void test_compare_variants_template_failure(testing & t) {
    // Test with template that causes failure during application (not construction)
    // We use a valid template syntax but one that will fail during application
    common_chat_template tmpl("{{ messages[0]['nonexistent_field'] }}", "", "");

    template_params params;
    params.messages = json::array({
        json {{"role", "user"}, {"content", "Hello"}}
    });

    auto modifier = [](template_params & p) {
        p.messages[0]["content"] = "World";
    };

    auto result = ::compare_variants(tmpl, params, modifier);

    t.assert_true("result should be nullopt on template failure", !result.has_value());
}

static void test_compare_variants_identity(testing & t) {
    // Test with identity modifier (no change)
    common_chat_template tmpl("{{ messages[0]['content'] }}", "", "");

    template_params params;
    params.messages = json::array({
        json {{"role", "user"}, {"content", "Hello"}}
    });

    // No modifier - should use identity
    auto result = ::compare_variants(tmpl, params, nullptr);

    if (!t.assert_true("result should have value", result.has_value())) {
        return;
    }
    t.assert_equal("prefix should be 'Hello'", "Hello", result->diff.prefix);
    t.assert_equal("left should be empty", "", result->diff.left);
    t.assert_equal("right should be empty", "", result->diff.right);
    t.assert_equal("suffix should be empty", "", result->diff.suffix);
}

// ============================================================================
// Seed-OSS Template Tool Calling Analysis Tests
// ============================================================================

static void test_seed_oss_tool_analysis(testing & t) {
    t.test("Seed-OSS tool presence", test_seed_oss_tool_presence);
    t.test("Seed-OSS call count", test_seed_oss_call_count);
    t.test("Seed-OSS function names", test_seed_oss_function_names);
    t.test("Seed-OSS argument count", test_seed_oss_argument_count);
    t.test("Seed-OSS args presence", test_seed_oss_args_presence);
    t.test("Seed-OSS tool with reasoning", test_seed_oss_tool_with_reasoning);
}

// Helper to load Seed-OSS template
static common_chat_template load_seed_oss_template(testing & t) {
    std::string template_path = "models/templates/ByteDance-Seed-OSS.jinja";
    std::ifstream fin(template_path, std::ios::binary);
    std::ostringstream buf;
    if (fin.is_open()) {
        buf << fin.rdbuf();
    }
    std::string template_source = buf.str();
    common_chat_template tmpl(template_source, "", "");
    t.assert_true("Seed-OSS template loaded successfully", template_source.length() > 0);
    return tmpl;
}

// Helper to build tool call JSON
static json build_tool_call(const std::string & name, const json & args, const std::string & id = "call_001") {
    return json{
        {"id", id},
        {"type", "function"},
        {"function", json{
            {"name", name},
            {"arguments", args}
        }}
    };
}

// Helper to build tools definition
static json build_tools_definition() {
    json parameters_schema = json::object();
    parameters_schema["type"] = "object";
    parameters_schema["properties"] = json::object();
    parameters_schema["properties"]["param1"] = json::object({
        {"type", "string"},
        {"description", "First parameter"}
    });
    parameters_schema["properties"]["param2"] = json::object({
        {"type", "string"},
        {"description", "Second parameter"}
    });
    parameters_schema["required"] = json::array({"param1", "param2"});

    return json::array({
        json{
            {"type", "function"},
            {"function", json{
                {"name", "test_function_name"},
                {"description", "A test function for debugging"},
                {"parameters", parameters_schema}
            }}
        }
    });
}

// T1: Compare with/without tool call (user, assistant)
static void test_seed_oss_tool_presence(testing & t) {
    common_chat_template tmpl = load_seed_oss_template(t);

    json assistant_no_tools = json{
        {"role", "assistant"},
        {"content", "Let me help you."}
    };

    json assistant_with_tools = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_function_name", json::object({{"param1", "value1"}, {"param2", "value2"}}))
        })}
    };

    json user_msg = json{
        {"role", "user"},
        {"content", "Hello, please help me."}
    };

    template_params params_no_tools;
    params_no_tools.messages = json::array({user_msg, assistant_no_tools});
    params_no_tools.tools = build_tools_definition();
    params_no_tools.add_generation_prompt = false;
    params_no_tools.enable_thinking = true;

    template_params params_with_tools;
    params_with_tools.messages = json::array({user_msg, assistant_with_tools});
    params_with_tools.tools = build_tools_definition();
    params_with_tools.add_generation_prompt = false;
    params_with_tools.enable_thinking = true;

    auto result = ::compare_variants(tmpl, params_no_tools,
        [&](template_params & p) {
            p.messages = params_with_tools.messages;
        });

    if (!t.assert_true("T1 result should have value", result.has_value())) {
        return;
    }

    const auto & diff = result->diff;
    t.assert_true("T1 prefix should contain system", diff.prefix.find("system") != std::string::npos);
    t.assert_true("T1 prefix should contain user", diff.prefix.find("user") != std::string::npos);
    t.assert_true("T1 prefix should contain assistant", diff.prefix.find("assistant") != std::string::npos);

    // Left should be the assistant content without tool
    t.assert_equal("T1 left should contain 'Let me help you.'", "Let me help you.", diff.left);

    // Right should contain the tool call markers
    t.assert_true("T1 right should contain tool_call begin", diff.right.find("<seed:tool_call>") != std::string::npos);
    t.assert_true("T1 right should contain function tag", diff.right.find("<function=test_function_name>") != std::string::npos);
    t.assert_true("T1 right should contain parameter=param1", diff.right.find("<parameter=param1>") != std::string::npos);
    t.assert_true("T1 right should contain parameter=param2", diff.right.find("<parameter=param2>") != std::string::npos);
    t.assert_true("T1 right should contain value1", diff.right.find("value1") != std::string::npos);
    t.assert_true("T1 right should contain value2", diff.right.find("value2") != std::string::npos);
    t.assert_true("T1 right should contain tool_call end", diff.right.find("</seed:tool_call>") != std::string::npos);

    // Suffix should be the eos token
    t.assert_equal("T1 suffix should be '<seed:eos>'", "<seed:eos>", diff.suffix);
}

// T2: Compare one vs two tool calls
static void test_seed_oss_call_count(testing & t) {
    common_chat_template tmpl = load_seed_oss_template(t);

    json assistant_one_call = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_function_name", json::object({{"param1", "value1"}, {"param2", "value2"}}))
        })}
    };

    json assistant_two_calls = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_function_name", json::object({{"param1", "value1"}, {"param2", "value2"}})),
            build_tool_call("test_function_name", json::object({{"param1", "value3"}, {"param2", "value4"}}), "call_002")
        })}
    };

    json user_msg = json{
        {"role", "user"},
        {"content", "Hello, please help me."}
    };

    template_params params_one;
    params_one.messages = json::array({user_msg, assistant_one_call});
    params_one.tools = build_tools_definition();
    params_one.add_generation_prompt = false;
    params_one.enable_thinking = true;

    auto result = ::compare_variants(tmpl, params_one,
        [&](template_params & p) {
            p.messages = json::array({user_msg, assistant_two_calls});
        });

    if (!t.assert_true("T2 result should have value", result.has_value())) {
        return;
    }

    const auto & diff = result->diff;

    // Prefix should include the first tool call
    t.assert_true("T2 prefix should contain first tool_call begin", diff.prefix.find("<seed:tool_call>") != std::string::npos);
    t.assert_true("T2 prefix should contain first function", diff.prefix.find("<function=test_function_name>") != std::string::npos);
    t.assert_true("T2 prefix should contain value1", diff.prefix.find("value1") != std::string::npos);
    t.assert_true("T2 prefix should contain value2", diff.prefix.find("value2") != std::string::npos);
    t.assert_true("T2 prefix should contain first tool_call end", diff.prefix.find("</seed:tool_call>") != std::string::npos);

    // Left should be empty (no second tool call in variant A)
    t.assert_equal("T2 left should be empty", "", diff.left);

    // Right should contain the second tool call
    t.assert_true("T2 right should contain second tool_call begin", diff.right.find("<seed:tool_call>") != std::string::npos);
    t.assert_true("T2 right should contain second function", diff.right.find("<function=test_function_name>") != std::string::npos);
    t.assert_true("T2 right should contain value3", diff.right.find("value3") != std::string::npos);
    t.assert_true("T2 right should contain value4", diff.right.find("value4") != std::string::npos);
    t.assert_true("T2 right should contain second tool_call end", diff.right.find("</seed:tool_call>") != std::string::npos);

    // Suffix should end with the eos token
    t.assert_equal("T2 suffix should end with '<seed:eos>'", "<seed:eos>", diff.suffix.substr(diff.suffix.length() - 10, 10));
}

// T3: Compare different function names
static void test_seed_oss_function_names(testing & t) {
    common_chat_template tmpl = load_seed_oss_template(t);

    // Build tools with two different function names
    json parameters_schema = json::object();
    parameters_schema["type"] = "object";
    parameters_schema["properties"] = json::object();
    parameters_schema["properties"]["arg1"] = json::object({
        {"type", "string"},
        {"description", "Argument 1"}
    });
    parameters_schema["required"] = json::array({"arg1"});

    json tools = json::array({
        json{
            {"type", "function"},
            {"function", json{
                {"name", "func_alpha"},
                {"description", "First function"},
                {"parameters", parameters_schema}
            }}
        },
        json{
            {"type", "function"},
            {"function", json{
                {"name", "func_beta"},
                {"description", "Second function"},
                {"parameters", parameters_schema}
            }}
        }
    });

    json assistant_func_alpha = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("func_alpha", json::object({{"arg1", "test_value"}}))
        })}
    };

    json assistant_func_beta = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("func_beta", json::object({{"arg1", "test_value"}}))
        })}
    };

    json user_msg = json{
        {"role", "user"},
        {"content", "Hello"}
    };

    template_params params_alpha;
    params_alpha.messages = json::array({user_msg, assistant_func_alpha});
    params_alpha.tools = tools;
    params_alpha.add_generation_prompt = false;
    params_alpha.enable_thinking = true;

    auto result = ::compare_variants(tmpl, params_alpha,
        [&](template_params & p) {
            p.messages = json::array({user_msg, assistant_func_beta});
        });

    if (!t.assert_true("T3 result should have value", result.has_value())) {
        return;
    }

    const auto & diff = result->diff;

    bool func_alpha_in_left = diff.left.find("func_alpha") != std::string::npos;
    bool func_alpha_in_prefix = diff.prefix.find("func_alpha") != std::string::npos;
    bool func_beta_in_right = diff.right.find("func_beta") != std::string::npos;
    bool func_beta_in_prefix = diff.prefix.find("func_beta") != std::string::npos;
    bool func_beta_in_suffix = diff.suffix.find("func_beta") != std::string::npos;

    // Left should contain func_alpha (or be in prefix)
    t.assert_true("T3 left should contain func_alpha (or prefix)", func_alpha_in_left || func_alpha_in_prefix);

    // Right should contain func_beta
    t.assert_true("T3 right should contain func_beta", func_beta_in_right || func_beta_in_prefix || func_beta_in_suffix);

    // Both should have the same parameter value (in common parts, not in diffs)
    // Since both have same args, test_value will be in prefix/suffix
    t.assert_true("T3 diff should contain test_value (in prefix or suffix)",
        diff.prefix.find("test_value") != std::string::npos || diff.suffix.find("test_value") != std::string::npos);
}

// T4: Compare different argument counts (zero, one, two parameters)
static void test_seed_oss_argument_count(testing & t) {
    common_chat_template tmpl = load_seed_oss_template(t);

    // Build tools with 0, 1, or 2 required parameters
    json params_2_required = json::object();
    params_2_required["type"] = "object";
    params_2_required["properties"] = json::object();
    params_2_required["properties"]["arg1"] = json::object({
        {"type", "string"},
        {"description", "Argument 1"}
    });
    params_2_required["properties"]["arg2"] = json::object({
        {"type", "string"},
        {"description", "Argument 2"}
    });
    params_2_required["required"] = json::array({"arg1", "arg2"});

    json params_1_required = json::object();
    params_1_required["type"] = "object";
    params_1_required["properties"] = json::object();
    params_1_required["properties"]["arg1"] = json::object({
        {"type", "string"},
        {"description", "Argument 1"}
    });
    params_1_required["required"] = json::array({"arg1"});

    json tools = json::array({
        json{
            {"type", "function"},
            {"function", json{
                {"name", "test_func"},
                {"description", "Test function"},
                {"parameters", params_2_required}
            }}
        }
    });

    // Test: zero args vs one arg
    json assistant_zero_args = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_func", json::object())
        })}
    };

    json assistant_one_arg = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_func", json::object({{"arg1", "value1"}}))
        })}
    };

    json assistant_two_args = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_func", json::object({{"arg1", "value1"}, {"arg2", "value2"}}))
        })}
    };

    json user_msg = json{
        {"role", "user"},
        {"content", "Hello"}
    };

    // Test zero vs one
    template_params params_zero;
    params_zero.messages = json::array({user_msg, assistant_zero_args});
    params_zero.tools = tools;
    params_zero.add_generation_prompt = false;
    params_zero.enable_thinking = true;

    auto result_zero_one = ::compare_variants(tmpl, params_zero,
        [&](template_params & p) {
            p.messages = json::array({user_msg, assistant_one_arg});
        });

    if (!t.assert_true("T4 zero vs one result should have value", result_zero_one.has_value())) {
        return;
    }
    t.assert_true("T4 zero vs one left should be empty or minimal", result_zero_one->diff.left.empty() || result_zero_one->diff.left == "");
    t.assert_true("T4 zero vs one right should contain arg1", result_zero_one->diff.right.find("arg1") != std::string::npos);

    // Test one vs two
    template_params params_one;
    params_one.messages = json::array({user_msg, assistant_one_arg});
    params_one.tools = tools;
    params_one.add_generation_prompt = false;
    params_one.enable_thinking = true;

    auto result_one_two = ::compare_variants(tmpl, params_one,
        [&](template_params & p) {
            p.messages = json::array({user_msg, assistant_two_args});
        });

    if (!t.assert_true("T4 one vs two result should have value", result_one_two.has_value())) {
        return;
    }

    const auto & diff4 = result_one_two->diff;
    t.assert_true("T4 one vs two left should contain arg1 (or prefix)",
        diff4.left.find("arg1") != std::string::npos || diff4.prefix.find("arg1") != std::string::npos);
    t.assert_true("T4 one vs two right should contain arg1 (or prefix)",
        diff4.right.find("arg1") != std::string::npos || diff4.prefix.find("arg1") != std::string::npos);
    t.assert_true("T4 one vs two right should contain arg2 (or prefix/suffix)",
        diff4.right.find("arg2") != std::string::npos || diff4.prefix.find("arg2") != std::string::npos || diff4.suffix.find("arg2") != std::string::npos);
}

// T5: Compare different argument values
static void test_seed_oss_args_presence(testing & t) {
    common_chat_template tmpl = load_seed_oss_template(t);

    json assistant_same_arg = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_function_name", json::object({{"param1", "value1"}}))
        })}
    };

    json assistant_other_arg = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_function_name", json::object({{"param2", "value2"}}))
        })}
    };

    json assistant_both_args = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_function_name", json::object({{"param1", "value1"}, {"param2", "value2"}}))
        })}
    };

    json user_msg = json{
        {"role", "user"},
        {"content", "Hello"}
    };

    template_params params_same;
    params_same.messages = json::array({user_msg, assistant_same_arg});
    params_same.tools = build_tools_definition();
    params_same.add_generation_prompt = false;
    params_same.enable_thinking = true;

    // Test same arg vs other arg
    auto result_same_other = ::compare_variants(tmpl, params_same,
        [&](template_params & p) {
            p.messages = json::array({user_msg, assistant_other_arg});
        });

    if (!t.assert_true("T5 same vs other result should have value", result_same_other.has_value())) {
        return;
    }
    const auto & diff5a = result_same_other->diff;
    t.assert_true("T5 same vs other left should contain param1 (or prefix/suffix)",
        diff5a.left.find("param1") != std::string::npos || diff5a.prefix.find("param1") != std::string::npos || diff5a.suffix.find("param1") != std::string::npos);
    t.assert_true("T5 same vs other left should contain value1 (or prefix/suffix)",
        diff5a.left.find("value1") != std::string::npos || diff5a.prefix.find("value1") != std::string::npos);
    t.assert_true("T5 same vs other right should contain param2 (or prefix/suffix)",
        diff5a.right.find("param2") != std::string::npos || diff5a.prefix.find("param2") != std::string::npos || diff5a.suffix.find("param2") != std::string::npos);
    t.assert_true("T5 same vs other right should contain value2 (or prefix/suffix)",
        diff5a.right.find("value2") != std::string::npos || diff5a.prefix.find("value2") != std::string::npos || diff5a.suffix.find("value2") != std::string::npos);

    // Test same arg vs both args
    auto result_same_both = ::compare_variants(tmpl, params_same,
        [&](template_params & p) {
            p.messages = json::array({user_msg, assistant_both_args});
        });

    if (!t.assert_true("T5 same vs both result should have value", result_same_both.has_value())) {
        return;
    }
    const auto & diff5b = result_same_both->diff;
    t.assert_true("T5 same vs both left should contain param1 (or prefix/suffix)",
        diff5b.left.find("param1") != std::string::npos || diff5b.prefix.find("param1") != std::string::npos || diff5b.suffix.find("param1") != std::string::npos);
    t.assert_true("T5 same vs both right should contain param1 (or prefix/suffix)",
        diff5b.right.find("param1") != std::string::npos || diff5b.prefix.find("param1") != std::string::npos || diff5b.suffix.find("param1") != std::string::npos);
    t.assert_true("T5 same vs both right should contain param2 (or prefix/suffix)",
        diff5b.right.find("param2") != std::string::npos || diff5b.prefix.find("param2") != std::string::npos || diff5b.suffix.find("param2") != std::string::npos);
}

// T6: Tool call with vs without reasoning_content
static void test_seed_oss_tool_with_reasoning(testing & t) {
    common_chat_template tmpl = load_seed_oss_template(t);

    json assistant_tool_only = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_function_name", json::object({{"param1", "value1"}, {"param2", "value2"}}))
        })}
    };

    json assistant_tool_with_reasoning = json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({
            build_tool_call("test_function_name", json::object({{"param1", "value1"}, {"param2", "value2"}}))
        })},
        {"reasoning_content", "I need to call the tool first."}
    };

    json user_msg = json{
        {"role", "user"},
        {"content", "Hello, please help me."}
    };

    template_params params_tool_only;
    params_tool_only.messages = json::array({user_msg, assistant_tool_only});
    params_tool_only.tools = build_tools_definition();
    params_tool_only.add_generation_prompt = false;
    params_tool_only.enable_thinking = true;

    auto result = ::compare_variants(tmpl, params_tool_only,
        [&](template_params & p) {
            p.messages = json::array({user_msg, assistant_tool_with_reasoning});
        });

    if (!t.assert_true("T6 result should have value", result.has_value())) {
        return;
    }

    const auto & diff = result->diff;

    // Left should be empty (no reasoning in variant A)
    t.assert_equal("T6 left should be empty", "", diff.left);

    // Right should contain the thinking token with reasoning content
    t.assert_true("T6 right should contain think begin", diff.right.find("<seed:think>") != std::string::npos);
    t.assert_true("T6 right should contain reasoning content", diff.right.find("I need to call the tool first.") != std::string::npos);
    t.assert_true("T6 right should contain think end", diff.right.find("</seed:think>") != std::string::npos);

    // Prefix should contain the assistant role
    t.assert_true("T6 prefix should contain assistant", diff.prefix.find("assistant") != std::string::npos);

    // Suffix should contain the tool call
    t.assert_true("T6 suffix should contain tool_call begin", diff.suffix.find("<seed:tool_call>") != std::string::npos);
    t.assert_true("T6 suffix should contain function name", diff.suffix.find("test_function_name") != std::string::npos);
    t.assert_true("T6 suffix should contain eos", diff.suffix.find("<seed:eos>") != std::string::npos);
}

static common_chat_template load_template(testing & t, const std::string & template_path) {
    std::ifstream fin(template_path, std::ios::binary);
    std::ostringstream buf;
    if (fin.is_open()) {
        buf << fin.rdbuf();
    }
    std::string template_source = buf.str();
    common_chat_template tmpl(template_source, "", "");
    t.assert_true("Nemotron template loaded successfully", template_source.length() > 0);
    return tmpl;
}

// ============================================================================
// Nemotron Template Analysis Tests
// ============================================================================
static common_chat_template load_nemotron_template(testing & t) {
    return load_template(t, "models/templates/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.jinja");
}

static void test_nemotron_analysis(testing & t) {
    t.test("Nemotron reasoning detection", test_nemotron_reasoning_detection);
    t.test("Nemotron tool format", test_nemotron_tool_format);
}

static void test_nemotron_reasoning_detection(testing & t) {
    common_chat_template tmpl = load_nemotron_template(t);

    // Test the comparison manually to see what's happening
    json user_msg = json{ { "role", "user" }, { "content", "Hello" } };
    json assistant_no_reasoning = json{
        { "role", "assistant" },
        { "content", "I can help." }
    };
    json assistant_with_reasoning = json{
        { "role", "assistant" },
        { "content", "I can help." },
        { "reasoning_content", "Let me think about this." }
    };

    template_params params;
    params.messages = json::array({ user_msg, assistant_no_reasoning });
    params.add_generation_prompt = false;
    params.enable_thinking = true;

    // Run differential analysis
    struct autoparser analysis;
    analysis.analyze_template(tmpl);

    // Check reasoning markers
    t.assert_equal("reasoning_start should be '<think>\\n'", "<think>\n", analysis.reasoning.start);
    t.assert_equal("reasoning_end should be '\\n</think>\\n'", "\n</think>\n", analysis.reasoning.end);

    // Check reasoning mode detection
    // Nemotron uses tag-based reasoning; prefill handles the template's forced markers
    t.assert_equal("reasoning should be TAG_BASED", reasoning_mode::TAG_BASED, analysis.reasoning.mode);

    // Make sure reasoning markers don't spill over to content markers
    t.assert_equal("content start should be empty", "", analysis.content.start);
    t.assert_equal("content end should be empty", "", analysis.content.end);

    t.assert_equal("content should be PLAIN", content_mode::PLAIN, analysis.content.mode);
}

static void test_nemotron_tool_format(testing & t) {
    common_chat_template tmpl = load_nemotron_template(t);

    // Run differential analysis
    struct autoparser analysis;
    analysis.analyze_template(tmpl);

    // Check tool markers - Nemotron uses per-call wrapping (each call individually wrapped)
    t.assert_equal("tool_section_start should be empty (per-call format)", "", analysis.tools.format.section_start);
    t.assert_equal("tool_section_end should be empty (per-call format)", "", analysis.tools.format.section_end);
    t.assert_equal("per_call_start should be '<tool_call>\\n'", "<tool_call>\n", analysis.tools.format.per_call_start);
    t.assert_equal("per_call_end should be '</tool_call>'", "</tool_call>", analysis.tools.format.per_call_end);
    t.assert_true("should support parallel calls", analysis.jinja_caps.supports_parallel_tool_calls);

    // Check function markers
    t.assert_equal("func_name_prefix should be '<function='", "<function=", analysis.tools.function.name_prefix);
    t.assert_equal("func_name_suffix should be '>\\n'", ">\n", analysis.tools.function.name_suffix);
    t.assert_equal("func_close should be '</function>\\n'", "</function>\n", analysis.tools.function.close);

    // Check argument markers (note: markers retain trailing newlines for proper parsing)
    t.assert_equal("arg_name_prefix should be '<parameter='", "<parameter=", analysis.tools.arguments.name_prefix);
    t.assert_equal("arg_name_suffix should be '>\\n'", ">\n", analysis.tools.arguments.name_suffix);
    t.assert_equal("arg_value_suffix should be '</parameter>\\n'", "</parameter>\n", analysis.tools.arguments.value_suffix);

    // Check format classification
    t.assert_true("tool format should be TAG_WITH_TAGGED", analysis.tools.format.mode == tool_format::TAG_WITH_TAGGED);

    // Verify tool support
    t.assert_true("should support tools", analysis.jinja_caps.supports_tools);
}

static common_chat_template load_cohere_template(testing & t) {
    return load_template(t, "models/templates/CohereForAI-c4ai-command-r7b-12-2024-tool_use.jinja");
}

static void test_cohere_analysis(testing & t) {
    t.test("Cohere reasoning detection", test_cohere_reasoning_detection);
}

static void test_cohere_reasoning_detection(testing & t) {
    common_chat_template tmpl = load_cohere_template(t);

    // Run differential analysis
    struct autoparser analysis;
    analysis.analyze_template(tmpl);

    // Check reasoning markers - Cohere uses special token format
    t.assert_equal("reasoning_start should be '<|START_THINKING|>'", "<|START_THINKING|>", analysis.reasoning.start);
    t.assert_equal("reasoning_end should be '<|END_THINKING|>'", "<|END_THINKING|>", analysis.reasoning.end);

    // Check reasoning mode - Cohere only shows reasoning with tool calls (TOOLS_ONLY)
    t.assert_equal("reasoning should be TOOLS_ONLY", reasoning_mode::TOOLS_ONLY, analysis.reasoning.mode);

    // Check content markers - Cohere wraps all content with START/END_RESPONSE
    t.assert_equal("content_start should be '<|START_RESPONSE|>'", "<|START_RESPONSE|>", analysis.content.start);
    t.assert_equal("content_end should be '<|END_RESPONSE|>'", "<|END_RESPONSE|>", analysis.content.end);

    // Content is always wrapped (both with and without tools)
    t.assert_equal("content should be ALWAYS_WRAPPED", content_mode::ALWAYS_WRAPPED, analysis.content.mode);
}

static void test_tool_format_cohere(testing & t) {
    common_chat_template tmpl = load_cohere_template(t);

    // Run differential analysis
    struct autoparser analysis;
    analysis.analyze_template(tmpl);

    // Check tool section markers - Cohere uses ACTION markers
    t.assert_equal("tool_section_start should be '<|START_ACTION|>'", "<|START_ACTION|>", analysis.tools.format.section_start);
    t.assert_equal("tool_section_end should be '<|END_ACTION|>'", "<|END_ACTION|>", analysis.tools.format.section_end);

    // JSON_NATIVE format has no per-call markers
    t.assert_equal("per_call_start should be empty", "", analysis.tools.format.per_call_start);
    t.assert_equal("per_call_end should be empty", "", analysis.tools.format.per_call_end);

    // JSON_NATIVE format has empty function markers (no XML-style markers)
    t.assert_equal("func_name_prefix should be empty", "", analysis.tools.function.name_prefix);
    t.assert_equal("func_name_suffix should be empty", "", analysis.tools.function.name_suffix);
    t.assert_equal("func_close should be empty", "", analysis.tools.function.close);

    // JSON_NATIVE format has empty args markers
    t.assert_equal("args_start should be empty", "", analysis.tools.arguments.start);
    t.assert_equal("args_end should be empty", "", analysis.tools.arguments.end);

    // JSON_NATIVE format has empty argument markers
    t.assert_equal("arg_name_prefix should be empty", "", analysis.tools.arguments.name_prefix);
    t.assert_equal("arg_name_suffix should be empty", "", analysis.tools.arguments.name_suffix);
    t.assert_equal("arg_value_prefix should be empty", "", analysis.tools.arguments.value_prefix);
    t.assert_equal("arg_value_suffix should be empty", "", analysis.tools.arguments.value_suffix);
    t.assert_equal("arg_separator should be empty", "", analysis.tools.arguments.separator);

    // Check JSON field names - Cohere uses non-standard names
    t.assert_equal("name_field should be 'tool_name'", "tool_name", analysis.tools.format.name_field);
    t.assert_equal("args_field should be 'parameters'", "parameters", analysis.tools.format.args_field);
    // This isn't a real tool call id field, i.e. with the OpenAI tool call ID format
    t.assert_equal("id_field should be 'tool_call_id'", "", analysis.tools.format.id_field);

    // Check format classification
    t.assert_equal("tool format should be JSON_NATIVE", tool_format::JSON_NATIVE, analysis.tools.format.mode);

    // Check flags
    t.assert_true("should support tools", analysis.jinja_caps.supports_tools);
    t.assert_true("should support parallel calls", analysis.jinja_caps.supports_parallel_tool_calls);
    t.assert_true("should not require nonnull content", !analysis.content.requires_nonnull_content);
    t.assert_true("tools_array_wrapped should be true", analysis.tools.format.tools_array_wrapped);
}

// ============================================================================
// SmolLM3 Template Analysis Tests
// Tests for templates that change system message when enable_thinking flips
// and prefill an empty <think></think> block in no-think mode.
// ============================================================================
static common_chat_template load_smollm3_template(testing & t) {
    return load_template(t, "models/templates/HuggingFaceTB-SmolLM3-3B.jinja");
}

static void test_smollm3_reasoning_detection(testing & t);

static void test_smollm3_analysis(testing & t) {
    t.test("SmolLM3 reasoning detection", test_smollm3_reasoning_detection);
}

static void test_smollm3_reasoning_detection(testing & t) {
    common_chat_template tmpl = load_smollm3_template(t);

    // Run differential analysis
    struct autoparser analysis;
    analysis.analyze_template(tmpl);

    // SmolLM3 uses <think>/<think> reasoning tags.
    // The template changes the entire system message when enable_thinking flips,
    // so the analyzer must compare isolated generation prompts (not full outputs).
    t.assert_equal("reasoning_start should be '<think>'", "<think>", analysis.reasoning.start);
    t.assert_equal("reasoning_end should be '</think>'", "</think>", analysis.reasoning.end);
    t.assert_equal("reasoning should be TAG_BASED", reasoning_mode::TAG_BASED, analysis.reasoning.mode);

    // Content should remain plain (no wrappers)
    t.assert_equal("content start should be empty", "", analysis.content.start);
    t.assert_equal("content end should be empty", "", analysis.content.end);
    t.assert_equal("content should be PLAIN", content_mode::PLAIN, analysis.content.mode);

    // Preserved tokens should include the reasoning markers
    bool has_think_start = std::find(analysis.preserved_tokens.begin(), analysis.preserved_tokens.end(), "<think>") != analysis.preserved_tokens.end();
    bool has_think_end = std::find(analysis.preserved_tokens.begin(), analysis.preserved_tokens.end(), "</think>") != analysis.preserved_tokens.end();
    t.assert_true("preserved_tokens should contain '<think>'", has_think_start);
    t.assert_true("preserved_tokens should contain '</think>'", has_think_end);
}

// ============================================================================
// standard_json_tools Format Tests
// ============================================================================

// Helper to build tools definition for tests
static json build_test_tools() {
    json parameters_schema = json::object();
    parameters_schema["type"] = "object";
    parameters_schema["properties"] = json::object();
    parameters_schema["properties"]["location"] = json::object({
        {"type", "string"},
        {"description", "The city and state"}
    });
    parameters_schema["properties"]["unit"] = json::object({
        {"type", "string"},
        {"description", "Temperature unit"},
        {"enum", json::array({"celsius", "fahrenheit"})}
    });
    parameters_schema["required"] = json::array({"location"});

    return json::array({
        json{
            {"type", "function"},
            {"function", json{
                {"name", "get_current_weather"},
                {"description", "Get the current weather in a given location"},
                {"parameters", parameters_schema}
            }}
        }
    });
}

static void test_standard_json_tools_formats(testing & t) {
    t.test("OpenAI format", test_standard_json_tools_openai);
    t.test("Cohere format", test_standard_json_tools_cohere);
    t.test("function-as-key format", test_standard_json_tools_function_key);
}

// Test 1: OpenAI Standard Format
// {"id": "call_abc", "function": {"name": "get_weather", "arguments": {"location": "NYC"}}}
static void test_standard_json_tools_openai(testing & t) {
    json tools = build_test_tools();

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto tool_call = p.standard_json_tools(
            "<tool_call>", "</tool_call>", tools,
            /* parallel */ true,
            /* force */ false,
            /* name_key */ "function.name",
            /* args_key */ "function.arguments",
            /* array_wrapped */ false,
            /* function_is_key */ false,
            /* call_id_key */ "id",
            /* gen_call_id_key */ "",
            /* parameters_order */ {}
        );
        return p.content(p.until("<tool_call>")) + p.optional(tool_call) + p.end();
    });

    std::string input =
        "Let me check the weather."
        "<tool_call>"
        R"({"id": "call_abc123", "function": {"name": "get_current_weather", "arguments": {"location": "NYC"}}})"
        "</tool_call>";

    common_peg_parse_context ctx(input);
    auto result = parser.parse(ctx);

    if (!t.assert_true("parse success", result.success())) {
        return;
    }

    common_chat_msg msg;
    auto mapper = common_chat_peg_mapper(msg);
    mapper.from_ast(ctx.ast, result);

    t.assert_equal("tool calls count", 1u, msg.tool_calls.size());
    if (!msg.tool_calls.empty()) {
        t.assert_equal("tool name", "get_current_weather", msg.tool_calls[0].name);
        t.assert_equal("tool id", "call_abc123", msg.tool_calls[0].id);
    }
    t.assert_true("content present", msg.content.find("Let me check the weather") != std::string::npos);
}

// Test 2: Cohere Format
// {"tool_call_id": 0, "tool_name": "get_weather", "parameters": {"location": "NYC"}}
static void test_standard_json_tools_cohere(testing & t) {
    json tools = build_test_tools();

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto tool_call = p.standard_json_tools(
            "<|START_ACTION|>[", "]<|END_ACTION|>", tools,
            /* parallel */ true,
            /* force */ false,
            /* name_key */ "tool_name",
            /* args_key */ "parameters",
            /* array_wrapped */ false,  // Brackets are part of section markers
            /* function_is_key */ false,
            /* call_id_key */ "",
            /* gen_call_id_key */ "tool_call_id",
            /* parameters_order */ {"tool_call_id", "tool_name", "parameters"}
        );
        return p.content(p.until("<|START_ACTION|>")) + p.optional(tool_call) + p.end();
    });

    std::string input =
        "Let me search for that."
        "<|START_ACTION|>["
        R"({"tool_call_id": 0, "tool_name": "get_current_weather", "parameters": {"location": "NYC", "unit": "celsius"}})"
        "]<|END_ACTION|>";

    common_peg_parse_context ctx(input);
    auto result = parser.parse(ctx);

    if (!t.assert_true("parse success", result.success())) {
        return;
    }

    common_chat_msg msg;
    auto mapper = common_chat_peg_mapper(msg);
    mapper.from_ast(ctx.ast, result);

    t.assert_equal("tool calls count", 1u, msg.tool_calls.size());
    if (!msg.tool_calls.empty()) {
        t.assert_equal("tool name", "get_current_weather", msg.tool_calls[0].name);
        t.assert_equal("tool id", "0", msg.tool_calls[0].id);
    }
    t.assert_true("content present", msg.content.find("Let me search") != std::string::npos);
}

// Test 3: Function-as-Key Format
// {"get_current_weather": {"id": "call-0001", "args": {"location": "NYC"}}}
static void test_standard_json_tools_function_key(testing & t) {
    json tools = build_test_tools();

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto tool_call = p.standard_json_tools(
            "<tool_calls>[", "]</tool_calls>", tools,
            /* parallel */ true,
            /* force */ false,
            /* name_key */ "",  // Name is the key itself
            /* args_key */ "args",
            /* array_wrapped */ false,
            /* function_is_key */ true,
            /* call_id_key */ "id",
            /* gen_call_id_key */ "",
            /* parameters_order */ {}
        );
        return p.content(p.until("<tool_calls>")) + p.optional(tool_call) + p.end();
    });

    std::string input =
        "I'll call the weather function."
        "<tool_calls>["
        R"({"get_current_weather": {"id": "call-0001", "args": {"location": "NYC", "unit": "celsius"}}})"
        "]</tool_calls>";

    common_peg_parse_context ctx(input);
    auto result = parser.parse(ctx);

    if (!t.assert_true("parse success", result.success())) {
        return;
    }

    common_chat_msg msg;
    auto mapper = common_chat_peg_mapper(msg);
    mapper.from_ast(ctx.ast, result);

    t.assert_equal("tool calls count", 1u, msg.tool_calls.size());
    if (!msg.tool_calls.empty()) {
        t.assert_equal("tool name", "get_current_weather", msg.tool_calls[0].name);
        t.assert_equal("tool id", "call-0001", msg.tool_calls[0].id);
    }
    t.assert_true("content present", msg.content.find("I'll call the weather") != std::string::npos);
}

// ============================================================================
// normalize_quotes_to_json Tests
// ============================================================================

// Copy of the function for isolated testing (original is static in chat-peg-parser.cpp)
static std::string normalize_quotes_to_json(const std::string & input) {
    std::string result;
    result.reserve(input.size() + 16);

    bool in_single_quoted = false;
    bool in_double_quoted = false;

    for (size_t i = 0; i < input.size(); ++i) {
        char c = input[i];

        if (c == '\\' && i + 1 < input.size()) {
            char next = input[i + 1];

            if (in_single_quoted) {
                if (next == '\'') {
                    result += '\'';
                    ++i;
                    continue;
                }
                if (next == '"') {
                    result += "\\\"";
                    ++i;
                    continue;
                }
                result += c;
                result += next;
                ++i;
                continue;
            }

            if (in_double_quoted) {
                result += c;
                result += next;
                ++i;
                continue;
            }

            result += c;
            continue;
        }

        if (c == '"') {
            if (in_single_quoted) {
                result += "\\\"";
            } else {
                in_double_quoted = !in_double_quoted;
                result += c;
            }
        } else if (c == '\'') {
            if (in_double_quoted) {
                result += c;
            } else if (in_single_quoted) {
                in_single_quoted = false;
                result += '"';
            } else {
                in_single_quoted = true;
                result += '"';
            }
        } else {
            result += c;
        }
    }

    return result;
}

static void test_normalize_quotes_to_json(testing & t) {
    t.test("basic single to double quotes", [](testing & t) {
        std::string input = "{'key': 'value'}";
        std::string expected = "{\"key\": \"value\"}";
        std::string result = normalize_quotes_to_json(input);
        t.assert_equal("basic conversion", expected, result);
    });

    t.test("escaped single quote inside single-quoted string", [](testing & t) {
        std::string input = "{'code': 'print(\\'hello\\')'}";
        std::string expected = "{\"code\": \"print('hello')\"}";
        std::string result = normalize_quotes_to_json(input);
        t.assert_equal("escaped single quote", expected, result);
    });

    t.test("double quote inside single-quoted string", [](testing & t) {
        std::string input = "{'msg': 'He said \"hi\"'}";
        std::string expected = "{\"msg\": \"He said \\\"hi\\\"\"}";
        std::string result = normalize_quotes_to_json(input);
        t.assert_equal("double quote escaping", expected, result);
    });

    t.test("nested backslash escapes", [](testing & t) {
        std::string input = "{'path': 'C:\\\\Users\\\\test'}";
        std::string expected = "{\"path\": \"C:\\\\Users\\\\test\"}";
        std::string result = normalize_quotes_to_json(input);
        t.assert_equal("backslash escaping", expected, result);
    });

    t.test("newline escapes", [](testing & t) {
        std::string input = "{'text': 'line1\\nline2'}";
        std::string expected = "{\"text\": \"line1\\nline2\"}";
        std::string result = normalize_quotes_to_json(input);
        t.assert_equal("newline escaping", expected, result);
    });

    t.test("mixed quotes", [](testing & t) {
        std::string input = "{\"already_double\": 'single_value'}";
        std::string expected = "{\"already_double\": \"single_value\"}";
        std::string result = normalize_quotes_to_json(input);
        t.assert_equal("mixed quotes", expected, result);
    });

    t.test("embedded quotes - the test case", test_normalize_quotes_with_embedded_quotes);
}

// Test case that mirrors the Seed-OSS failing test scenario
static void test_normalize_quotes_with_embedded_quotes(testing & t) {
    // This is similar to the Seed-OSS template test case
    // The input has embedded double quotes like "14" and "bar" inside string values
    std::string input = "{'filename': 'foo.cpp', 'oldString': 'def foo(arg = \"14\"):\\n    return arg + \"bar\"\\n', 'newString': 'def foo(arg = \"15\"):\\n    pass\\n'}";

    // Expected: Python single quotes -> JSON double quotes, internal double quotes escaped
    std::string expected = "{\"filename\": \"foo.cpp\", \"oldString\": \"def foo(arg = \\\"14\\\"):\\n    return arg + \\\"bar\\\"\\n\", \"newString\": \"def foo(arg = \\\"15\\\"):\\n    pass\\n\"}";

    std::string result = normalize_quotes_to_json(input);

    t.assert_equal("normalize quotes with embedded double quotes", expected, result);

    // Also verify the result is valid JSON
    try {
        json parsed = json::parse(result);
        t.assert_true("result is valid JSON", true);
        t.assert_equal("filename field", "foo.cpp", parsed["filename"].get<std::string>());
        t.assert_true("oldString contains embedded quotes",
            parsed["oldString"].get<std::string>().find("\"14\"") != std::string::npos);
        t.assert_true("newString contains embedded quotes",
            parsed["newString"].get<std::string>().find("\"15\"") != std::string::npos);
    } catch (const std::exception & e) {
        t.assert_true(std::string("JSON parse failed: ") + e.what(), false);
    }
}

// ============================================================================
// TAG_WITH_TAGGED Argument Parsing Tests
// ============================================================================

// Build tools definition for edit function
static json build_edit_tool() {
    json parameters_schema = json::object();
    parameters_schema["type"] = "object";
    parameters_schema["properties"] = json::object();
    parameters_schema["properties"]["filename"] = json::object({
        {"type", "string"},
        {"description", "Path of file to edit"}
    });
    parameters_schema["properties"]["oldString"] = json::object({
        {"type", "string"},
        {"description", "String to replace"}
    });
    parameters_schema["properties"]["newString"] = json::object({
        {"type", "string"},
        {"description", "New (replacement) value"}
    });
    parameters_schema["required"] = json::array({"filename", "oldString", "newString"});

    return json::array({
        json{
            {"type", "function"},
            {"function", json{
                {"name", "edit"},
                {"description", "Edit a file"},
                {"parameters", parameters_schema}
            }}
        }
    });
}

// Test that reproduces the Seed-OSS template issue with embedded quotes
static void test_tagged_args_with_embedded_quotes(testing & t) {
    json tools = build_edit_tool();

    // Build a parser for TAG_WITH_TAGGED format like Seed-OSS/Nemotron
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        // Build tool choice for the edit function
        auto tool_choice = p.choice();

        for (const auto & tool_def : tools) {
            if (!tool_def.contains("function")) { continue; }
            const auto & function = tool_def.at("function");
            std::string name = function.at("name");
            const auto & params = function.at("parameters");

            if (!params.contains("properties") || !params.at("properties").is_object()) { continue; }

            const auto & properties = params.at("properties");

            // Build argument parsers
            std::vector<common_peg_parser> arg_parsers;
            for (const auto & [param_name, param_schema] : properties.items()) {
                auto arg = p.tool_arg(
                    p.tool_arg_open(p.literal("<parameter=") + p.tool_arg_name(p.literal(param_name)) + p.literal(">")) +
                    p.space() +
                    p.tool_arg_string_value(p.until("</parameter>")) +
                    p.space() +
                    p.tool_arg_close(p.literal("</parameter>"))
                );
                arg_parsers.push_back(p.optional(p.rule("arg-" + param_name, arg)));
            }

            // Build arg sequence with space() between
            common_peg_parser args_seq = p.eps();
            for (size_t i = 0; i < arg_parsers.size(); i++) {
                if (i > 0) {
                    args_seq = args_seq + p.space();
                }
                args_seq = args_seq + arg_parsers[i];
            }

            auto func_parser =
                p.tool_open(p.literal("<function=") + p.tool_name(p.literal(name)) + p.literal(">")) +
                p.space() + args_seq + p.space() +
                p.tool_close(p.literal("</function>"));

            tool_choice |= p.rule("tool-" + name, p.tool(func_parser));
        }

        auto tool_section =
            p.literal("<seed:tool_call>") + p.space() +
            tool_choice +
            p.space() + p.literal("</seed:tool_call>");

        return p.content(p.until("<seed:tool_call>")) + p.optional(tool_section) + p.end();
    });

    // The exact input from the failing test
    std::string input =
        "<seed:tool_call>\n"
        "<function=edit>\n"
        "<parameter=filename>\n"
        "foo.cpp\n"
        "</parameter>\n"
        "<parameter=oldString>"
        "def foo(arg = \"14\"):\n"
        "    return arg + \"bar\"\n"
        "\n"
        "</parameter>\n"
        "<parameter=newString>"
        "def foo(arg = \"15\"):\n"
        "    pass\n"
        "\n"
        "</parameter>\n"
        "</function>\n"
        "</seed:tool_call>";

    common_peg_parse_context ctx(input);
    auto result = parser.parse(ctx);

    if (!t.assert_true("parse success", result.success())) {
        return;
    }

    common_chat_msg msg;
    auto mapper = common_chat_peg_mapper(msg);
    mapper.from_ast(ctx.ast, result);

    t.assert_equal("tool calls count", 1u, msg.tool_calls.size());

    if (!msg.tool_calls.empty()) {
        t.assert_equal("tool name", "edit", msg.tool_calls[0].name);

        // Parse the arguments as JSON to verify they're valid
        std::string args = msg.tool_calls[0].arguments;

        try {
            json parsed = json::parse(args);
            t.assert_true("arguments is valid JSON", true);

            // Verify each field has proper value
            t.assert_equal("filename", "foo.cpp", parsed.value("filename", ""));

            std::string oldString = parsed.value("oldString", "");
            t.assert_true("oldString contains embedded quotes",
                oldString.find("\"14\"") != std::string::npos);
            t.assert_true("oldString contains bar with quotes",
                oldString.find("\"bar\"") != std::string::npos);

            std::string newString = parsed.value("newString", "");
            t.assert_true("newString contains embedded quotes",
                newString.find("\"15\"") != std::string::npos);

        } catch (const std::exception & e) {
            t.assert_true(std::string("arguments should be valid JSON: ") + e.what(), false);
        }
    }
}

// ============================================================================
// Synthetic Control-Token Template (selectattr('id', 'defined') + unique +
// undefined membership in tool-call IDs + tool_choice=required)
// ============================================================================

static void test_ctrl_token_tool_calls_analysis(testing & t) {
    static const std::string tmpl_src = R"jinja(
{%- if tools is defined and tools -%}
<|system|>Tools: {{ tools | tojson }}<|end|>
{%- endif -%}
{%- set ns = namespace(skip_until=0) -%}
{%- for message in messages -%}
  {%- if loop.index0 < ns.skip_until -%}
  {%- elif message.role == 'system' -%}
<|system|>{{ message.content }}<|end|>
  {%- elif message.role == 'user' -%}
<|user|>{{ message.content }}<|end|>
  {%- elif message.role == 'assistant' -%}
<|assistant|>
    {%- if message.reasoning_content is defined and message.reasoning_content -%}
<ctrl1>{{ message.reasoning_content }}<ctrl2>
    {%- endif -%}
    {%- if message.content is defined and message.content -%}
{{ message.content }}
    {%- endif -%}
    {%- if message.tool_calls is defined and message.tool_calls -%}
      {%- set call_ids = message.tool_calls | selectattr('id', 'defined') | map(attribute='id') | unique | list -%}
      {%- for tc in message.tool_calls -%}
<ctrl3>{{ {'name': tc.function.name, 'arguments': tc.function.arguments} | tojson }}<ctrl4>
      {%- endfor -%}
      {%- set results = namespace(messages=[]) -%}
      {%- for next_msg in messages[loop.index:] -%}
        {%- if next_msg.role == 'tool' -%}
          {%- set _ = results.messages.append(next_msg) -%}
        {%- else -%}
          {%- break -%}
        {%- endif -%}
      {%- endfor -%}
      {%- if results.messages -%}
        {%- set ns.skip_until = loop.index + results.messages | length -%}
<|end|><|tool|>
        {%- for cid in call_ids -%}
          {%- for result in results.messages if result.tool_call_id is defined and result.tool_call_id == cid -%}
<ctrl5>{{ result.content }}<ctrl6>
          {%- endfor -%}
        {%- endfor -%}
        {%- for result in results.messages if result.tool_call_id not in call_ids -%}
<ctrl5>{{ result.content }}<ctrl6>
        {%- endfor -%}
      {%- endif -%}
    {%- endif -%}
<|end|>
  {%- elif message.role == 'tool' -%}
<|tool|><ctrl5>{{ message.content }}<ctrl6><|end|>
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
<|assistant|>
  {%- if enable_thinking is defined and enable_thinking == false -%}
<ctrl1><ctrl2>
  {%- else -%}
<ctrl1>
  {%- endif -%}
{%- endif -%}
)jinja";

    common_chat_template tmpl(tmpl_src, "", "");
    const auto & caps = tmpl.original_caps();
    t.assert_true("caps.supports_tools", caps.supports_tools);
    t.assert_true("caps.supports_tool_calls", caps.supports_tool_calls);
    t.assert_true("caps.supports_object_arguments", caps.supports_object_arguments);
    t.assert_true("caps.supports_parallel_tool_calls", caps.supports_parallel_tool_calls);

    struct autoparser analysis;
    analysis.analyze_template(tmpl);

    t.assert_equal("reasoning mode should be TAG_BASED", reasoning_mode::TAG_BASED, analysis.reasoning.mode);
    t.assert_equal("reasoning start should be <ctrl1>", "<ctrl1>", analysis.reasoning.start);
    t.assert_equal("reasoning end should be <ctrl2>", "<ctrl2>", analysis.reasoning.end);

    t.assert_equal("tool mode should be JSON_NATIVE", tool_format::JSON_NATIVE, analysis.tools.format.mode);
    t.assert_equal("tool section_start should be empty", "", analysis.tools.format.section_start);
    t.assert_equal("per_call_start should be <ctrl3>", "<ctrl3>", analysis.tools.format.per_call_start);
    t.assert_equal("per_call_end should be <ctrl4>", "<ctrl4>", analysis.tools.format.per_call_end);

    for (const std::string & tok : {std::string("<ctrl1>"), std::string("<ctrl2>"), std::string("<ctrl3>"), std::string("<ctrl4>")}) {
        const bool found = std::find(analysis.preserved_tokens.begin(), analysis.preserved_tokens.end(), tok) != analysis.preserved_tokens.end();
        t.assert_true("preserved_tokens should contain " + tok, found);
    }

    auto tmpls = common_chat_templates_init(/* model= */ nullptr, tmpl_src);

    common_chat_tool lookup_tool;
    lookup_tool.name = "lookup";
    lookup_tool.description = "Look up a key";
    lookup_tool.parameters = R"({"type":"object","properties":{"key":{"type":"string"}},"required":["key"]})";

    common_chat_msg user_msg;
    user_msg.role = "user";
    user_msg.content = "Look up key A";

    // Turn 1: tool_choice=required with enable_thinking=false and parallel_tool_calls=false
    common_chat_templates_inputs inputs;
    inputs.messages = {user_msg};
    inputs.tools = {lookup_tool};
    inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    inputs.enable_thinking = false;
    inputs.parallel_tool_calls = false;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

    const auto params = common_chat_templates_apply(tmpls.get(), inputs);
    t.assert_equal("format should be PEG_NATIVE", COMMON_CHAT_FORMAT_PEG_NATIVE, params.format);
    t.assert_true("grammar should be non-empty for tool_choice=required", !params.grammar.empty());
    t.assert_true("grammar_lazy should be false for tool_choice=required", !params.grammar_lazy);
    t.assert_true("required grammar should reference <ctrl3>", params.grammar.find("<ctrl3>") != std::string::npos);
    t.assert_true("required grammar should reference <ctrl4>", params.grammar.find("<ctrl4>") != std::string::npos);

    common_chat_parser_params parse_params(params);
    parse_params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    parse_params.parser.load(params.parser);

    const std::string model_output = R"(<ctrl3>{"name":"lookup","arguments":{"key":"A"}}<ctrl4>)";
    const auto parsed = common_chat_parse(model_output, /* is_partial= */ false, parse_params);
    t.assert_equal("parsed tool_calls count", 1u, parsed.tool_calls.size());
    if (!parsed.tool_calls.empty()) {
        t.assert_equal("parsed tool name", "lookup", parsed.tool_calls[0].name);
        const auto args_json = json::parse(parsed.tool_calls[0].arguments);
        t.assert_equal("parsed tool arg key", "A", args_json.value("key", ""));
    }

    // Turn 1b: tool_choice=auto with enable_thinking=true parses reasoning + tool call and plain text
    common_chat_templates_inputs auto_inputs = inputs;
    auto_inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
    auto_inputs.enable_thinking = true;
    const auto auto_params = common_chat_templates_apply(tmpls.get(), auto_inputs);
    t.assert_true("auto grammar should be non-empty", !auto_params.grammar.empty());
    t.assert_true("auto grammar should be lazy", auto_params.grammar_lazy);
    t.assert_true("auto grammar triggers should not be empty", !auto_params.grammar_triggers.empty());

    common_chat_parser_params auto_parse_params(auto_params);
    auto_parse_params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    auto_parse_params.parser.load(auto_params.parser);

    const auto parsed_think_tool = common_chat_parse(
        R"(plan<ctrl2><ctrl3>{"name":"lookup","arguments":{"key":"A"}}<ctrl4>)",
        /* is_partial= */ false, auto_parse_params);
    t.assert_equal("auto parsed reasoning", "plan", parsed_think_tool.reasoning_content);
    t.assert_equal("auto parsed tool_calls count", 1u, parsed_think_tool.tool_calls.size());

    const auto parsed_plain = common_chat_parse(
        "plan<ctrl2>The answer is 42.",
        /* is_partial= */ false, auto_parse_params);
    t.assert_equal("plain parsed reasoning", "plan", parsed_plain.reasoning_content);
    t.assert_equal("plain parsed content", "The answer is 42.", parsed_plain.content);
    t.assert_equal("plain parsed tool_calls count", 0u, parsed_plain.tool_calls.size());

    // Turn 2: render tool history including a tool call without id and a tool result without tool_call_id
    common_chat_msg assistant_msg;
    assistant_msg.role = "assistant";
    assistant_msg.tool_calls = {
        {"lookup", R"({"key":"A"})", "call_1"},
        {"lookup", R"({"key":"B"})", ""},
    };

    common_chat_msg matched_tool_result;
    matched_tool_result.role = "tool";
    matched_tool_result.tool_call_id = "call_1";
    matched_tool_result.content = "val_A";

    common_chat_msg unmatched_tool_result;
    unmatched_tool_result.role = "tool";
    unmatched_tool_result.content = "val_B_no_id";

    common_chat_templates_inputs turn2_inputs = inputs;
    turn2_inputs.messages = {user_msg, assistant_msg, matched_tool_result, unmatched_tool_result};
    turn2_inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;

    const auto turn2_params = common_chat_templates_apply(tmpls.get(), turn2_inputs);
    t.assert_true("turn 2 prompt should contain matched tool result",
        turn2_params.prompt.find("<ctrl5>val_A<ctrl6>") != std::string::npos);
    t.assert_true("turn 2 prompt should contain unmatched tool result (missing tool_call_id)",
        turn2_params.prompt.find("<ctrl5>val_B_no_id<ctrl6>") != std::string::npos);

    // Build an in-memory byte-level GPT-2 BPE vocabulary with the template's control tokens
    // so we can validate generated GBNF grammars through the real llama_sampler API on all platforms.
    auto append_utf8 = [](std::string & out, uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    };
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gmeta(gguf_init_empty(), gguf_free);
    if (!t.assert_true("gguf_init_empty should succeed", gmeta != nullptr)) {
        return;
    }
    gguf_set_val_str(gmeta.get(), "general.architecture", "llama");
    gguf_set_val_u32(gmeta.get(), "llama.context_length", 4096);
    gguf_set_val_u32(gmeta.get(), "llama.embedding_length", 32);
    gguf_set_val_u32(gmeta.get(), "llama.block_count", 1);
    gguf_set_val_u32(gmeta.get(), "llama.feed_forward_length", 32);
    gguf_set_val_u32(gmeta.get(), "llama.attention.head_count", 1);
    gguf_set_val_f32(gmeta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(gmeta.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(gmeta.get(), "tokenizer.ggml.pre", "default");

    std::vector<std::string> words;
    words.reserve(264);
    uint32_t shifted = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        std::string word;
        append_utf8(word, printable ? b : 256 + shifted++);
        words.push_back(std::move(word));
    }
    const std::vector<std::string> controls = {
        "<|assistant|>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<|end|>", "[BOS]"
    };
    words.insert(words.end(), controls.begin(), controls.end());

    std::vector<const char *> token_ptrs;
    token_ptrs.reserve(words.size());
    for (const auto & w : words) {
        token_ptrs.push_back(w.c_str());
    }
    std::vector<int32_t> token_types(words.size(), LLAMA_TOKEN_TYPE_NORMAL);
    std::fill(token_types.begin() + 256, token_types.end(), LLAMA_TOKEN_TYPE_CONTROL);
    gguf_set_arr_str(gmeta.get(), "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(gmeta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    gguf_set_arr_str(gmeta.get(), "tokenizer.ggml.merges", token_ptrs.data(), 0);
    gguf_set_val_u32(gmeta.get(), "tokenizer.ggml.eos_token_id", static_cast<uint32_t>(words.size() - 2));
    gguf_set_val_u32(gmeta.get(), "tokenizer.ggml.bos_token_id", static_cast<uint32_t>(words.size() - 1));
    gguf_set_val_bool(gmeta.get(), "tokenizer.ggml.add_bos_token", false);

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    mparams.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> vmodel(
        llama_model_init_from_user(gmeta.get(), nullptr, nullptr, mparams), llama_model_free);
    if (!t.assert_true("synthetic vocab model should initialize", vmodel != nullptr)) {
        return;
    }
    const llama_vocab * vocab = llama_model_get_vocab(vmodel.get());
    const llama_token eos = llama_vocab_eos(vocab);

    using sampler_ptr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

    auto sampler_allowed = [](llama_sampler * smpl, llama_token id) -> bool {
        llama_token_data tok = { id, 0.0f, 0.0f };
        llama_token_data_array arr = { &tok, 1, -1, false };
        llama_sampler_apply(smpl, &arr);
        return std::isfinite(tok.logit);
    };

    auto sampler_feed = [&](llama_sampler * smpl, const std::string & text) -> bool {
        const auto toks = common_tokenize(vocab, text, /* add_special= */ false, /* parse_special= */ true);
        for (const auto id : toks) {
            if (!sampler_allowed(smpl, id)) {
                return false;
            }
            try {
                llama_sampler_accept(smpl, id);
            } catch (const std::exception &) {
                return false;
            }
        }
        return true;
    };

    auto grammar_accepts_required = [&](const common_chat_params & chat_params, const std::string & output) -> bool {
        sampler_ptr smpl(llama_sampler_init_grammar(vocab, chat_params.grammar.c_str(), "root"), llama_sampler_free);
        if (!smpl) {
            return false;
        }
        if (!sampler_feed(smpl.get(), chat_params.generation_prompt)) {
            return false;
        }
        if (!sampler_feed(smpl.get(), output)) {
            return false;
        }
        return sampler_allowed(smpl.get(), eos);
    };

    auto grammar_accepts_lazy = [&](const common_chat_params & chat_params, const std::string & output) -> bool {
        std::vector<std::string> patterns;
        for (const auto & trig : chat_params.grammar_triggers) {
            if (trig.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
                patterns.push_back(regex_escape(trig.value));
            } else if (trig.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN) {
                patterns.push_back(trig.value);
            }
        }
        std::vector<const char *> pattern_ptrs;
        pattern_ptrs.reserve(patterns.size());
        for (const auto & pat : patterns) {
            pattern_ptrs.push_back(pat.c_str());
        }
        sampler_ptr smpl(
            llama_sampler_init_grammar_lazy_patterns(
                vocab, chat_params.grammar.c_str(), "root",
                pattern_ptrs.data(), pattern_ptrs.size(), nullptr, 0),
            llama_sampler_free);
        if (!smpl) {
            return false;
        }
        if (!sampler_feed(smpl.get(), output)) {
            return false;
        }
        return sampler_allowed(smpl.get(), eos);
    };

    const std::string call_a = R"(<ctrl3>{"name":"lookup","arguments":{"key":"A"}}<ctrl4>)";
    const std::string call_b = R"(<ctrl3>{"name":"lookup","arguments":{"key":"B"}}<ctrl4>)";
    const std::string comma_in_one_wrapper =
        R"(<ctrl3>{"name":"lookup","arguments":{"key":"A"}},{"name":"lookup","arguments":{"key":"B"}}<ctrl4>)";

    // Grammar enforcement for tool_choice=REQUIRED, parallel_tool_calls=false
    t.test("required parallel_tool_calls=false grammar", [&](testing & t) {
        t.assert_true("rejects immediate EOS before any call", !grammar_accepts_required(params, ""));
        t.assert_true("accepts single <ctrl3>...<ctrl4> call", grammar_accepts_required(params, call_a));
        t.assert_true("accepts single call with trailing newline", grammar_accepts_required(params, call_a + "\n"));
        t.assert_true("rejects two adjacent <ctrl3>...<ctrl4> calls", !grammar_accepts_required(params, call_a + call_b));
        t.assert_true("rejects two newline-separated calls", !grammar_accepts_required(params, call_a + "\n" + call_b));
        t.assert_true("rejects comma-separated objects in one wrapper",
            !grammar_accepts_required(params, comma_in_one_wrapper));
    });

    // Grammar enforcement and parsing for tool_choice=REQUIRED, parallel_tool_calls=true
    t.test("required parallel_tool_calls=true grammar", [&](testing & t) {
        common_chat_templates_inputs parallel_inputs = inputs;
        parallel_inputs.parallel_tool_calls = true;
        const auto parallel_params = common_chat_templates_apply(tmpls.get(), parallel_inputs);

        t.assert_true("rejects immediate EOS before any call", !grammar_accepts_required(parallel_params, ""));
        t.assert_true("accepts single call", grammar_accepts_required(parallel_params, call_a));
        t.assert_true("accepts two adjacent calls", grammar_accepts_required(parallel_params, call_a + call_b));
        t.assert_true("accepts two newline-separated calls",
            grammar_accepts_required(parallel_params, call_a + "\n" + call_b + "\n"));
        t.assert_true("rejects comma-separated objects inside a single wrapper",
            !grammar_accepts_required(parallel_params, comma_in_one_wrapper));

        common_chat_parser_params parallel_parse_params(parallel_params);
        parallel_parse_params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        parallel_parse_params.parser.load(parallel_params.parser);
        const auto parsed_two = common_chat_parse(call_a + call_b, /* is_partial= */ false, parallel_parse_params);
        t.assert_equal("parsed parallel tool_calls count", 2u, parsed_two.tool_calls.size());
        if (parsed_two.tool_calls.size() == 2) {
            t.assert_equal("first tool name", "lookup", parsed_two.tool_calls[0].name);
            t.assert_equal("second tool name", "lookup", parsed_two.tool_calls[1].name);
            t.assert_equal("first tool arg key", "A", json::parse(parsed_two.tool_calls[0].arguments).value("key", ""));
            t.assert_equal("second tool arg key", "B", json::parse(parsed_two.tool_calls[1].arguments).value("key", ""));
        }
    });

    // Grammar structure and lazy enforcement for tool_choice=AUTO (both parallel=false and parallel=true)
    t.test("auto non-nullable single trigger rule", [&](testing & t) {
        for (const bool parallel : { false, true }) {
            common_chat_templates_inputs cur_inputs = auto_inputs;
            cur_inputs.parallel_tool_calls = parallel;
            const auto cur_params = common_chat_templates_apply(tmpls.get(), cur_inputs);

            t.assert_true("auto grammar is lazy", cur_params.grammar_lazy);
            t.assert_equal("auto grammar has single trigger", 1u, cur_params.grammar_triggers.size());
            if (!cur_params.grammar_triggers.empty()) {
                t.assert_equal("auto trigger value is <ctrl3>", "<ctrl3>", cur_params.grammar_triggers[0].value);
            }

            // Root rule must reference a single non-duplicated trigger rule (no nested tool-call | tool-calls).
            bool found_single_root = false;
            bool found_tool_calls_rule = false;
            for (const auto & line : string_split(cur_params.grammar, "\n")) {
                if (line == "root ::= tool-call") {
                    found_single_root = true;
                }
                if (line.rfind("tool-calls ::=", 0) == 0) {
                    found_tool_calls_rule = true;
                }
            }
            t.assert_true("lazy root should be 'root ::= tool-call'", found_single_root);
            t.assert_true("should not emit duplicate tool-calls trigger rule", !found_tool_calls_rule);

            // Eager check at root: the trigger rule itself must NOT be nullable (EOS at empty input rejected).
            sampler_ptr eager_root(llama_sampler_init_grammar(vocab, cur_params.grammar.c_str(), "root"), llama_sampler_free);
            t.assert_true("lazy grammar should compile", eager_root != nullptr);
            if (eager_root) {
                t.assert_true("trigger rule root must not accept empty string (non-nullable)",
                    !sampler_allowed(eager_root.get(), eos));
            }

            // Lazy sampler behavior: plain text never triggers; tool call triggers and obeys parallel_tool_calls.
            t.assert_true("lazy accepts plain text without tool calls",
                grammar_accepts_lazy(cur_params, "plan<ctrl2>The answer is 42."));
            t.assert_true("lazy accepts reasoning + single tool call",
                grammar_accepts_lazy(cur_params, "plan<ctrl2>" + call_a));
            t.assert_equal("lazy two consecutive calls matches parallel_tool_calls",
                parallel, grammar_accepts_lazy(cur_params, "plan<ctrl2>" + call_a + call_b));
            t.assert_true("lazy rejects comma-separated objects in one wrapper",
                !grammar_accepts_lazy(cur_params, "plan<ctrl2>" + comma_in_one_wrapper));

            common_chat_parser_params cur_parse_params(cur_params);
            cur_parse_params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
            cur_parse_params.parser.load(cur_params.parser);

            const auto parsed_plain_cur = common_chat_parse(
                "plan<ctrl2>The answer is 42.", /* is_partial= */ false, cur_parse_params);
            t.assert_equal("auto plain reasoning", "plan", parsed_plain_cur.reasoning_content);
            t.assert_equal("auto plain content", "The answer is 42.", parsed_plain_cur.content);
            t.assert_equal("auto plain tool_calls count", 0u, parsed_plain_cur.tool_calls.size());

            if (parallel) {
                const auto parsed_two_cur = common_chat_parse(
                    "plan<ctrl2>" + call_a + "\n" + call_b, /* is_partial= */ false, cur_parse_params);
                t.assert_equal("auto parallel reasoning", "plan", parsed_two_cur.reasoning_content);
                t.assert_equal("auto parallel tool_calls count", 2u, parsed_two_cur.tool_calls.size());
            }
        }
    });

    // When initialized with a model vocabulary, control-token protocol markers must be
    // constrained to their exact CONTROL token IDs in GBNF so the grammar cannot emit
    // ordinary text spellings ("<", "ctrl", "4", ">") that common_chat_source_allows_literal rejects.
    t.test("control token grammar enforcement and streaming diff", [&](testing & t) {
        const auto ctrl3_ids = common_tokenize(vocab, "<ctrl3>", /* add_special= */ false, /* parse_special= */ true);
        const auto ctrl4_ids = common_tokenize(vocab, "<ctrl4>", /* add_special= */ false, /* parse_special= */ true);
        if (!t.assert_equal("ctrl3 single control token", 1u, ctrl3_ids.size()) ||
            !t.assert_equal("ctrl4 single control token", 1u, ctrl4_ids.size())) {
            return;
        }
        const std::string ctrl3_rule = "<[" + std::to_string(ctrl3_ids[0]) + "]>";
        const std::string ctrl4_rule = "<[" + std::to_string(ctrl4_ids[0]) + "]>";

        auto model_tmpls = common_chat_templates_init(vmodel.get(), tmpl_src);
        const auto model_params = common_chat_templates_apply(model_tmpls.get(), inputs);

        t.assert_true("model grammar constrains <ctrl3> by token id",
            model_params.grammar.find(ctrl3_rule) != std::string::npos);
        t.assert_true("model grammar constrains <ctrl4> by token id",
            model_params.grammar.find(ctrl4_rule) != std::string::npos);
        t.assert_true("model grammar does not allow ordinary text <ctrl3>",
            model_params.grammar.find("\"<ctrl3>\"") == std::string::npos);
        t.assert_true("model grammar does not allow ordinary text <ctrl4>",
            model_params.grammar.find("\"<ctrl4>\"") == std::string::npos);

        using segment = std::pair<std::string, bool>;  // (text, parse_special)
        auto feed_segments = [&](llama_sampler * smpl, const std::vector<segment> & segs) -> bool {
            for (const auto & [text, parse_special] : segs) {
                const auto toks = common_tokenize(vocab, text, /* add_special= */ false, parse_special);
                for (const auto id : toks) {
                    if (!sampler_allowed(smpl, id)) {
                        return false;
                    }
                    try {
                        llama_sampler_accept(smpl, id);
                    } catch (const std::exception &) {
                        return false;
                    }
                }
            }
            return true;
        };

        auto required_accepts_segments = [&](const std::vector<segment> & segs) -> bool {
            sampler_ptr smpl(llama_sampler_init_grammar(vocab, model_params.grammar.c_str(), "root"), llama_sampler_free);
            if (!smpl) {
                return false;
            }
            if (!feed_segments(smpl.get(), {{ model_params.generation_prompt, true }})) {
                return false;
            }
            if (!feed_segments(smpl.get(), segs)) {
                return false;
            }
            return sampler_allowed(smpl.get(), eos);
        };

        const std::string call_json_nl = R"({"name":"lookup","arguments":{"key":"A"}})" "\n\n";

        t.assert_true("rejects ordinary-text <ctrl3> opener",
            !required_accepts_segments({{ "<ctrl3>", false }, { call_json_nl, false }, { "<ctrl4>", true }}));
        t.assert_true("rejects ordinary-text <ctrl4> closer after newlines",
            !required_accepts_segments({{ "<ctrl3>", true }, { call_json_nl, false }, { "<ctrl4>", false }, { "\n  ", false }}));
        t.assert_true("accepts real control <ctrl3> and <ctrl4> with inner and trailing whitespace",
            required_accepts_segments({{ "<ctrl3>", true }, { call_json_nl, false }, { "<ctrl4>", true }, { "\n  ", false }}));
        t.assert_true("still rejects second real control <ctrl3> when parallel_tool_calls=false",
            !required_accepts_segments({
                { "<ctrl3>", true }, { call_json_nl, false }, { "<ctrl4>", true }, { "\n  ", false },
                { "<ctrl3>", true }, { call_json_nl, false }, { "<ctrl4>", true }
            }));

        // Incremental token-by-token streaming parse with control-token provenance and diff checks.
        common_chat_parser_params stream_pp(model_params);
        stream_pp.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        stream_pp.parser.load(model_params.parser);
        stream_pp.set_vocab(vocab);

        const std::vector<segment> stream_segs = {
            { "<ctrl3>", true },
            { call_json_nl, false },
            { "<ctrl4>", true },
            { "\n  ", false },
        };
        std::string accumulated;
        common_chat_output_source source;
        source.valid = true;
        common_chat_msg prev_msg;
        prev_msg.role = "assistant";
        bool diff_ok = true;
        for (const auto & [text, parse_special] : stream_segs) {
            for (const auto id : common_tokenize(vocab, text, /* add_special= */ false, parse_special)) {
                const std::string piece = common_token_to_piece(vocab, id, /* special= */ true);
                if (llama_vocab_is_control(vocab, id)) {
                    source.controls.push_back({ accumulated.size(), accumulated.size() + piece.size(), id });
                }
                accumulated += piece;
                try {
                    const auto cur_msg = common_chat_parse(accumulated, /* is_partial= */ true, stream_pp, &source);
                    if (!cur_msg.empty()) {
                        (void) common_chat_msg_diff::compute_diffs(prev_msg, cur_msg);
                        prev_msg = cur_msg;
                    }
                } catch (const std::exception &) {
                    diff_ok = false;
                    break;
                }
            }
            if (!diff_ok) {
                break;
            }
        }
        t.assert_true("incremental partial streaming diffs succeed without error", diff_ok);

        common_chat_msg final_msg;
        bool final_ok = true;
        try {
            final_msg = common_chat_parse(accumulated, /* is_partial= */ false, stream_pp, &source);
            (void) common_chat_msg_diff::compute_diffs(prev_msg, final_msg);
        } catch (const std::exception &) {
            final_ok = false;
        }
        t.assert_true("final non-partial parse and diff succeed", final_ok);
        t.assert_equal("final streamed tool_calls count", 1u, final_msg.tool_calls.size());
        if (!final_msg.tool_calls.empty()) {
            t.assert_equal("final streamed tool name", "lookup", final_msg.tool_calls[0].name);
            t.assert_equal("final streamed tool key", "A", json::parse(final_msg.tool_calls[0].arguments).value("key", ""));
        }

        // Lazy grammar (tool_choice=AUTO): ordinary text "<ctrl3>" in prose must not crash or
        // falsely trigger; a subsequent real control <ctrl3> must trigger and enforce real <ctrl4>.
        common_chat_templates_inputs model_auto_inputs = auto_inputs;
        model_auto_inputs.parallel_tool_calls = false;
        const auto model_auto_params = common_chat_templates_apply(model_tmpls.get(), model_auto_inputs);

        auto lazy_accepts_segments = [&](const std::vector<segment> & segs) -> bool {
            std::vector<std::string> patterns;
            for (const auto & trig : model_auto_params.grammar_triggers) {
                if (trig.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
                    patterns.push_back(regex_escape(trig.value));
                }
            }
            std::vector<const char *> pattern_ptrs;
            for (const auto & pat : patterns) {
                pattern_ptrs.push_back(pat.c_str());
            }
            sampler_ptr smpl(
                llama_sampler_init_grammar_lazy_patterns(
                    vocab, model_auto_params.grammar.c_str(), "root",
                    pattern_ptrs.data(), pattern_ptrs.size(), nullptr, 0),
                llama_sampler_free);
            if (!smpl) {
                return false;
            }
            if (!feed_segments(smpl.get(), segs)) {
                return false;
            }
            return sampler_allowed(smpl.get(), eos);
        };

        t.assert_true("lazy grammar ignores ordinary-text <ctrl3> in prose",
            lazy_accepts_segments({
                { "plan", false }, { "<ctrl2>", true },
                { "Mentioning <ctrl3> as literal prose.", false }
            }));
        t.assert_true("lazy grammar triggers on real <ctrl3> after literal <ctrl3> and rejects ordinary <ctrl4>",
            !lazy_accepts_segments({
                { "plan", false }, { "<ctrl2>", true },
                { "Example <ctrl3>: ", false },
                { "<ctrl3>", true }, { call_json_nl, false }, { "<ctrl4>", false }, { "\n  ", false }
            }));
        t.assert_true("lazy grammar triggers on real <ctrl3> after literal <ctrl3> and accepts real <ctrl4>",
            lazy_accepts_segments({
                { "plan", false }, { "<ctrl2>", true },
                { "Example <ctrl3>: ", false },
                { "<ctrl3>", true }, { call_json_nl, false }, { "<ctrl4>", true }, { "\n  ", false }
            }));
    });

    t.test("lazy grammar trigger replay edge cases", [&](testing & t) {
        const auto ctrl3_ids = common_tokenize(vocab, "<ctrl3>", /* add_special= */ false, /* parse_special= */ true);
        if (!t.assert_equal("ctrl3 single control token", 1u, ctrl3_ids.size())) {
            return;
        }
        const llama_token ctrl3_id = ctrl3_ids[0];
        const std::string ctrl3_grammar = "root ::= <[" + std::to_string(ctrl3_id) + "]> \"{\"";

        auto single_tok = [&](const std::string & s) -> llama_token {
            const auto ids = common_tokenize(vocab, s, /* add_special= */ false, /* parse_special= */ false);
            return ids.size() == 1 ? ids[0] : LLAMA_TOKEN_NULL;
        };

        const llama_token tok_lbrace = single_tok("{");
        const llama_token tok_x      = single_tok("x");
        const llama_token tok_A      = single_tok("A");
        const llama_token tok_B      = single_tok("B");
        const llama_token tok_X      = single_tok("X");
        const llama_token tok_Y      = single_tok("Y");

        // F1: anchored pattern ^.*(<ctrl3>)$ must still trigger on a later real control token
        // after an earlier ordinary-text "<ctrl3>" was rejected as a token-provenance mismatch.
        {
            const char * patterns[] = { "^.*(<ctrl3>)$" };
            sampler_ptr smpl(
                llama_sampler_init_grammar_lazy_patterns(
                    vocab, ctrl3_grammar.c_str(), "root",
                    patterns, 1, nullptr, 0),
                llama_sampler_free);
            if (t.assert_true("F1 lazy sampler created", smpl != nullptr)) {
                bool ordinary_ok = true;
                for (const auto id : common_tokenize(vocab, "<ctrl3>", false, false)) {
                    try {
                        llama_sampler_accept(smpl.get(), id);
                    } catch (const std::exception &) {
                        ordinary_ok = false;
                        break;
                    }
                }
                t.assert_true("F1 ordinary <ctrl3> rolled back without error", ordinary_ok);
                t.assert_true("F1 stays awaiting trigger after ordinary <ctrl3>", sampler_allowed(smpl.get(), eos));

                bool real_ok = true;
                try {
                    llama_sampler_accept(smpl.get(), ctrl3_id);
                } catch (const std::exception &) {
                    real_ok = false;
                }
                t.assert_true("F1 accepts subsequent real control <ctrl3>", real_ok);
                t.assert_true("F1 anchored trigger allows '{' after real <ctrl3>", sampler_allowed(smpl.get(), tok_lbrace));
                t.assert_true("F1 anchored trigger rejects EOS before '{'", !sampler_allowed(smpl.get(), eos));
                t.assert_true("F1 anchored trigger rejects 'x' before '{'", !sampler_allowed(smpl.get(), tok_x));
            }

            // F1 (non-greedy and character-class prefixes): exclude rejected capture positions
            // while evaluating all prefix/suffix conditions on the exact unmodified bytes.
            auto check_f1_prefix_pattern = [&](const char * label, const char * pattern, bool expect_triggered) {
                const char * pats[] = { pattern };
                sampler_ptr smpl_p(
                    llama_sampler_init_grammar_lazy_patterns(
                        vocab, ctrl3_grammar.c_str(), "root",
                        pats, 1, nullptr, 0),
                    llama_sampler_free);
                if (!t.assert_true(std::string(label) + " sampler created", smpl_p != nullptr)) {
                    return;
                }
                bool ordinary_ok = true;
                for (const auto id : common_tokenize(vocab, "<ctrl3> text ", false, false)) {
                    try {
                        llama_sampler_accept(smpl_p.get(), id);
                    } catch (const std::exception &) {
                        ordinary_ok = false;
                        break;
                    }
                }
                t.assert_true(std::string(label) + " ordinary '<ctrl3> text ' rolled back without error", ordinary_ok);
                t.assert_true(std::string(label) + " stays awaiting trigger after ordinary '<ctrl3> text '",
                    sampler_allowed(smpl_p.get(), eos));

                bool real_ok = true;
                try {
                    llama_sampler_accept(smpl_p.get(), ctrl3_id);
                } catch (const std::exception &) {
                    real_ok = false;
                }
                t.assert_true(std::string(label) + " accepts subsequent real control <ctrl3>", real_ok);
                t.assert_true(std::string(label) + " allows '{' after real <ctrl3>",
                    sampler_allowed(smpl_p.get(), tok_lbrace));
                if (expect_triggered) {
                    t.assert_true(std::string(label) + " rejects EOS before '{'", !sampler_allowed(smpl_p.get(), eos));
                    t.assert_true(std::string(label) + " rejects 'x' before '{'", !sampler_allowed(smpl_p.get(), tok_x));
                } else {
                    t.assert_true(std::string(label) + " keeps EOS allowed (prefix did not match)",
                        sampler_allowed(smpl_p.get(), eos));
                    t.assert_true(std::string(label) + " keeps 'x' allowed (prefix did not match)",
                        sampler_allowed(smpl_p.get(), tok_x));
                }
            };

            check_f1_prefix_pattern("F1 non-greedy", "^.*?(<ctrl3>).*$", true);
            check_f1_prefix_pattern("F1 printable-ascii prefix", "^[ -~]*(<ctrl3>)$", true);
            check_f1_prefix_pattern("F1 negated-lt prefix", "^[^<]*(<ctrl3>)$", false);
            check_f1_prefix_pattern("F1 non-greedy printable-ascii prefix", "^[ -~]*?(<ctrl3>).*$", true);
            check_f1_prefix_pattern("F1 non-greedy negated-lt prefix", "^[^<]*?(<ctrl3>).*$", false);
            check_f1_prefix_pattern("F8 POSIX printable class", "^[[:print:]]*?(<ctrl3>).*$", true);
            check_f1_prefix_pattern("F8 negated POSIX cntrl class", "^[^[:cntrl:]]*?(<ctrl3>).*$", true);
            check_f1_prefix_pattern("F8 POSIX digit class non-match", "^[[:digit:]]*?(<ctrl3>).*$", false);
            check_f1_prefix_pattern("F1 non-greedy capture alternation", "^.*?(<ctrl3>|<ctrl4>).*$", true);
            check_f1_prefix_pattern("F5 empty leading capture group", "^(\\s*).*?(<ctrl3>).*$", true);
            check_f1_prefix_pattern("F5 capture inside positive lookahead", "^.*?(?=(<ctrl3>)).*$", true);
            check_f1_prefix_pattern("F5 top-level alternation with full-match branch", "(<ctrl4>)|<ctrl3>", true);
            check_f1_prefix_pattern("F5 non-capturing alternation with full-match branch", "(?:(<ctrl4>)|<ctrl3>)", true);
            check_f1_prefix_pattern("F5 nested capture inside empty outer capture lookahead", "^.*?((?=(<ctrl3>))).*$", true);
            check_f1_prefix_pattern("F5 nested lookahead with consuming tail", "^.*?((?=(<ctrl3>)).*)$", true);
            check_f1_prefix_pattern("F5 later nonselecting capture after lookahead capture", "^(?=.*?(<ctrl3>))(.*)$", true);
            check_f1_prefix_pattern("F5 anchored non-capturing alternation with capture branch", "^(?:<ctrl3>|.*?text (<ctrl3>)).*$", true);
            check_f1_prefix_pattern("F10 failed backreference after lookahead", R"(^(?:(?=.*(<ctrl3>|$))(<ctrl3>) text \1|(<ctrl3>).*)$)", false);

            // F7: preserve ECMAScript traversal order across eligible matches (lazy vs greedy).
            {
                const std::string f7_grammar =
                    "root ::= <[" + std::to_string(ctrl3_id) + "]> \"{\" | \"text \" <[" + std::to_string(ctrl3_id) + "]> \"X\"";
                const llama_token tok_z = single_tok("z");

                auto check_f7_traversal = [&](const char * label, const char * pattern, llama_token expect_allowed, llama_token expect_rejected) {
                    const char * pats[] = { pattern };
                    sampler_ptr smpl_f7(
                        llama_sampler_init_grammar_lazy_patterns(
                            vocab, f7_grammar.c_str(), "root",
                            pats, 1, nullptr, 0),
                        llama_sampler_free);
                    if (!t.assert_true(std::string(label) + " sampler created", smpl_f7 != nullptr)) {
                        return;
                    }
                    bool ordinary_ok = true;
                    for (const auto id : common_tokenize(vocab, "<ctrl3> text ", false, false)) {
                        try {
                            llama_sampler_accept(smpl_f7.get(), id);
                        } catch (const std::exception &) {
                            ordinary_ok = false;
                            break;
                        }
                    }
                    if (!t.assert_true(std::string(label) + " ordinary '<ctrl3> text ' rolled back without error", ordinary_ok)) {
                        return;
                    }
                    t.assert_true(std::string(label) + " stays awaiting trigger after ordinary '<ctrl3> text '",
                        sampler_allowed(smpl_f7.get(), eos));

                    bool real_ok = true;
                    try {
                        llama_sampler_accept(smpl_f7.get(), ctrl3_id);
                    } catch (const std::exception &) {
                        real_ok = false;
                    }
                    if (t.assert_true(std::string(label) + " accepts subsequent real control <ctrl3>", real_ok)) {
                        t.assert_true(std::string(label) + " allows expected branch continuation",
                            sampler_allowed(smpl_f7.get(), expect_allowed));
                        t.assert_true(std::string(label) + " rejects alternate branch continuation",
                            !sampler_allowed(smpl_f7.get(), expect_rejected));
                        t.assert_true(std::string(label) + " rejects EOS before continuation",
                            !sampler_allowed(smpl_f7.get(), eos));
                        t.assert_true(std::string(label) + " rejects 'z' before continuation",
                            !sampler_allowed(smpl_f7.get(), tok_z));
                    }
                };

                // Lazy ^.*? reaches group 2 ("text <ctrl3>") at byte 8 before group 1 at byte 13 -> allows 'X'.
                check_f7_traversal("F7 lazy traversal selects byte 8", "^.*?(?:(<ctrl3>)|(text <ctrl3>)).*$", tok_X, tok_lbrace);
                // Greedy ^.* reaches group 1 ("<ctrl3>") at byte 13 first -> allows '{'.
                check_f7_traversal("F7 greedy traversal selects byte 13", "^.*(?:(<ctrl3>)|(text <ctrl3>)).*$", tok_lbrace, tok_X);
            }

            // F9: ambiguous suffixes (?:.|\s)*$ on long prose must not blow up the search budget
            // or drop a later genuine control marker; and true search-budget exhaustion must throw
            // rather than silently returning no match.
            {
                auto check_f9_ambiguous_suffix = [&](const char * label, const char * pattern, size_t n_repeats) {
                    const char * pats[] = { pattern };
                    sampler_ptr smpl_f9(
                        llama_sampler_init_grammar_lazy_patterns(
                            vocab, ctrl3_grammar.c_str(), "root",
                            pats, 1, nullptr, 0),
                        llama_sampler_free);
                    if (!t.assert_true(std::string(label) + " sampler created", smpl_f9 != nullptr)) {
                        return;
                    }
                    std::string prefix = "<ctrl3>";
                    for (size_t i = 0; i < n_repeats; ++i) {
                        prefix += " text";
                    }
                    bool ordinary_ok = true;
                    for (const auto id : common_tokenize(vocab, prefix, false, false)) {
                        try {
                            llama_sampler_accept(smpl_f9.get(), id);
                        } catch (const std::exception &) {
                            ordinary_ok = false;
                            break;
                        }
                    }
                    if (!t.assert_true(std::string(label) + " ordinary prefix rolled back without error", ordinary_ok)) {
                        return;
                    }
                    t.assert_true(std::string(label) + " stays awaiting trigger after ordinary prefix",
                        sampler_allowed(smpl_f9.get(), eos));

                    bool real_ok = true;
                    try {
                        llama_sampler_accept(smpl_f9.get(), ctrl3_id);
                    } catch (const std::exception &) {
                        real_ok = false;
                    }
                    if (t.assert_true(std::string(label) + " accepts subsequent real control <ctrl3>", real_ok)) {
                        t.assert_true(std::string(label) + " allows '{' after real <ctrl3>",
                            sampler_allowed(smpl_f9.get(), tok_lbrace));
                        t.assert_true(std::string(label) + " rejects EOS before '{'",
                            !sampler_allowed(smpl_f9.get(), eos));
                        t.assert_true(std::string(label) + " rejects 'x' before '{'",
                            !sampler_allowed(smpl_f9.get(), tok_x));
                    }
                };

                check_f9_ambiguous_suffix("F9 20x ambiguous suffix", "^.*?(<ctrl3>)(?:.|\\s)*$", 20);
                check_f9_ambiguous_suffix("F9 40x ambiguous suffix", "^.*?(<ctrl3>)(?:.|\\s)*$", 40);
                check_f9_ambiguous_suffix("F9 40x ambiguous suffix inside lookahead", "^(?=.*?(<ctrl3>)(?:.|\\s)*$).*$", 40);
                check_f9_ambiguous_suffix("F9 20x ambiguous suffix after preceding lookahead", "^.*?(?=.*)(<ctrl3>)(?:.|\\s)*$", 20);
                check_f9_ambiguous_suffix("F11 100x after preceding lookahead", R"(^.*?(?=.*)(<ctrl3>)(?:.|\s)*$)", 100);
                check_f9_ambiguous_suffix("F11 100x after capturing lookahead", R"(^.*?(?=.*($))(<ctrl3>)(?:.|\s)*$)", 100);
                // Each endpoint of .* in the lookahead exports the same marker. Repeating the
                // suffix search for all 751 endpoints would exhaust the budget on the ($) group.
                check_f9_ambiguous_suffix("F11 repeated marker capture", R"(^.*?(?=(<ctrl3>).*)(?:.|\s)*($))", 150);

                // Verify search-budget exhaustion is surfaced as an error (distinct from no match).
                // Guard intermediate prefixes with (?=.*x$) so fast-path std::regex never fails
                // before the final 'x' token arrives, and check the specific budget diagnostic.
                const char * exhaust_pats[] = { "^(?=.*x$)(?:(<ctrl3>)(?:(a)|a)*x)*$" };
                sampler_ptr smpl_ex(
                    llama_sampler_init_grammar_lazy_patterns(
                        vocab, ctrl3_grammar.c_str(), "root",
                        exhaust_pats, 1, nullptr, 0),
                    llama_sampler_free);
                if (t.assert_true("F9 exhaustion sampler created", smpl_ex != nullptr)) {
                    const std::string ex_prefix = "<ctrl3>" + std::string(22, 'a');
                    bool prefix_ok = true;
                    for (const auto id : common_tokenize(vocab, ex_prefix, false, false)) {
                        try {
                            llama_sampler_accept(smpl_ex.get(), id);
                        } catch (const std::exception &) {
                            prefix_ok = false;
                            break;
                        }
                    }
                    t.assert_true("F9 exhaustion prefix tokens before 'x' succeed without error", prefix_ok);

                    bool threw_budget_msg = false;
                    try {
                        llama_sampler_accept(smpl_ex.get(), tok_x);
                    } catch (const std::runtime_error & e) {
                        threw_budget_msg = std::string(e.what()).find("search budget exhausted") != std::string::npos;
                    }
                    t.assert_true("F9 budget exhaustion reports specific budget error on final token", threw_budget_msg);
                }
            }

            // Verify prefixed ordinary prose with ^.*?((?=(<ctrl3>))).*$ stays unconstrained
            // (rejecting byte 8 must not cause a spurious full-match replay at byte 0), and a
            // subsequent real control ID enforces '{' while rejecting EOS and 'x'.
            {
                const char * nested_la_pats[] = { "^.*?((?=(<ctrl3>))).*$" };
                sampler_ptr smpl_la(
                    llama_sampler_init_grammar_lazy_patterns(
                        vocab, ctrl3_grammar.c_str(), "root",
                        nested_la_pats, 1, nullptr, 0),
                    llama_sampler_free);
                if (t.assert_true("F5 prefixed prose nested-lookahead sampler created", smpl_la != nullptr)) {
                    bool ordinary_ok = true;
                    for (const auto id : common_tokenize(vocab, "Mention <ctrl3>", false, false)) {
                        try {
                            llama_sampler_accept(smpl_la.get(), id);
                        } catch (const std::exception &) {
                            ordinary_ok = false;
                            break;
                        }
                    }
                    if (t.assert_true("F5 prefixed ordinary 'Mention <ctrl3>' stays unconstrained without error", ordinary_ok)) {
                        t.assert_true("F5 prefixed ordinary 'Mention <ctrl3>' keeps EOS allowed",
                            sampler_allowed(smpl_la.get(), eos));
                        t.assert_true("F5 prefixed ordinary 'Mention <ctrl3>' keeps 'x' allowed",
                            sampler_allowed(smpl_la.get(), tok_x));

                        bool real_ok = true;
                        try {
                            llama_sampler_accept(smpl_la.get(), ctrl3_id);
                        } catch (const std::exception &) {
                            real_ok = false;
                        }
                        if (t.assert_true("F5 prefixed prose accepts subsequent real control <ctrl3>", real_ok)) {
                            t.assert_true("F5 prefixed prose allows '{' after real <ctrl3>",
                                sampler_allowed(smpl_la.get(), tok_lbrace));
                            t.assert_true("F5 prefixed prose rejects EOS before '{'",
                                !sampler_allowed(smpl_la.get(), eos));
                            t.assert_true("F5 prefixed prose rejects 'x' before '{'",
                                !sampler_allowed(smpl_la.get(), tok_x));
                        }
                    }
                }
            }
        }

        // F2: overlapping trigger patterns must preserve configured pattern order rather than
        // choosing the smallest capture offset.
        {
            const char * overlap_grammar = "root ::= \"ABX\" | \"BY\"";
            const char * patterns_b_first[] = { "^A(B)$", "^(AB)$" };
            sampler_ptr smpl_b(
                llama_sampler_init_grammar_lazy_patterns(
                    vocab, overlap_grammar, "root",
                    patterns_b_first, 2, nullptr, 0),
                llama_sampler_free);
            if (t.assert_true("F2 first-order sampler created", smpl_b != nullptr)) {
                llama_sampler_accept(smpl_b.get(), tok_A);
                llama_sampler_accept(smpl_b.get(), tok_B);
                t.assert_true("F2 ^A(B)$ first allows 'Y'", sampler_allowed(smpl_b.get(), tok_Y));
                t.assert_true("F2 ^A(B)$ first rejects 'X'", !sampler_allowed(smpl_b.get(), tok_X));
            }

            const char * patterns_ab_first[] = { "^(AB)$", "^A(B)$" };
            sampler_ptr smpl_ab(
                llama_sampler_init_grammar_lazy_patterns(
                    vocab, overlap_grammar, "root",
                    patterns_ab_first, 2, nullptr, 0),
                llama_sampler_free);
            if (t.assert_true("F2 second-order sampler created", smpl_ab != nullptr)) {
                llama_sampler_accept(smpl_ab.get(), tok_A);
                llama_sampler_accept(smpl_ab.get(), tok_B);
                t.assert_true("F2 ^(AB)$ first allows 'X'", sampler_allowed(smpl_ab.get(), tok_X));
                t.assert_true("F2 ^(AB)$ first rejects 'Y'", !sampler_allowed(smpl_ab.get(), tok_Y));
            }
        }

        // F3: a genuine control-token trigger followed by an invalid payload must remain an
        // observable replay error (not silently drop the constraint), whereas an ordinary-text
        // false marker before 'x' rolls back cleanly.
        {
            const char * patterns[] = { "(<ctrl3>)." };
            sampler_ptr smpl_real(
                llama_sampler_init_grammar_lazy_patterns(
                    vocab, ctrl3_grammar.c_str(), "root",
                    patterns, 1, nullptr, 0),
                llama_sampler_free);
            if (t.assert_true("F3 real-trigger sampler created", smpl_real != nullptr)) {
                llama_sampler_accept(smpl_real.get(), ctrl3_id);
                bool threw = false;
                try {
                    llama_sampler_accept(smpl_real.get(), tok_x);
                } catch (const std::runtime_error &) {
                    threw = true;
                }
                t.assert_true("F3 genuine trigger + invalid 'x' reports replay error", threw);
            }

            sampler_ptr smpl_false(
                llama_sampler_init_grammar_lazy_patterns(
                    vocab, ctrl3_grammar.c_str(), "root",
                    patterns, 1, nullptr, 0),
                llama_sampler_free);
            if (t.assert_true("F3 false-marker sampler created", smpl_false != nullptr)) {
                bool ordinary_x_ok = true;
                for (const auto id : common_tokenize(vocab, "<ctrl3>x", false, false)) {
                    try {
                        llama_sampler_accept(smpl_false.get(), id);
                    } catch (const std::exception &) {
                        ordinary_x_ok = false;
                        break;
                    }
                }
                t.assert_true("F3 ordinary <ctrl3> + 'x' rolls back without error", ordinary_x_ok);
                t.assert_true("F3 stays awaiting trigger after ordinary <ctrl3> + 'x'", sampler_allowed(smpl_false.get(), eos));

                // Subsequent genuine <ctrl3> + '{' still triggers and accepts EOS.
                bool real_brace_ok = true;
                try {
                    llama_sampler_accept(smpl_false.get(), ctrl3_id);
                    llama_sampler_accept(smpl_false.get(), tok_lbrace);
                } catch (const std::exception &) {
                    real_brace_ok = false;
                }
                t.assert_true("F3 triggers on subsequent real <ctrl3> + '{'", real_brace_ok);
                t.assert_true("F3 allows EOS after real <ctrl3> + '{'", sampler_allowed(smpl_false.get(), eos));
            }
        }

        // F3 (ordinary payload token ID) and F4 (multi-char token spanning prefix + control marker)
        // using the real Qwen2 vocabulary.
        std::unique_ptr<llama_model, decltype(&llama_model_free)> qmodel(
            llama_model_load_from_file("models/ggml-vocab-qwen2.gguf", mparams), llama_model_free);
        if (t.assert_true("qwen2 vocab model loads", qmodel != nullptr)) {
            const llama_vocab * qvocab = llama_model_get_vocab(qmodel.get());
            const llama_token   qeos   = llama_vocab_eos(qvocab);
            constexpr llama_token im_start_id = 151644; // "<|im_start|>" (CONTROL)
            constexpr llama_token ok_tok_id   = 3925;   // "OK" (NORMAL)
            constexpr llama_token o_tok_id    = 46;     // "O" (NORMAL)
            constexpr llama_token k_tok_id    = 42;     // "K" (NORMAL)

            t.assert_true("qwen2 <|im_start|> is control token", llama_vocab_is_control(qvocab, im_start_id));
            t.assert_true("qwen2 'OK' token is ordinary non-control token", !llama_vocab_is_control(qvocab, ok_tok_id));
            t.assert_equal("qwen2 'OK' piece", "OK", common_token_to_piece(qvocab, ok_tok_id, true));

            // F3: genuine control opener followed by an ordinary token-ID mismatch ('O' + 'K'
            // where grammar requires single normal token <[3925]> "OK") must still throw.
            {
                const char * qgrammar  = "root ::= <[151644]> <[3925]>";
                const char * qpatterns[] = { "(<\\|im_start\\|>).." };
                sampler_ptr smpl_ok(
                    llama_sampler_init_grammar_lazy_patterns(
                        qvocab, qgrammar, "root",
                        qpatterns, 1, nullptr, 0),
                    llama_sampler_free);
                if (t.assert_true("F3 qwen2 ordinary token-id sampler created", smpl_ok != nullptr)) {
                    llama_sampler_accept(smpl_ok.get(), im_start_id);
                    llama_sampler_accept(smpl_ok.get(), o_tok_id);
                    bool threw = false;
                    try {
                        llama_sampler_accept(smpl_ok.get(), k_tok_id);
                    } catch (const std::runtime_error &) {
                        threw = true;
                    }
                    t.assert_true("F3 ordinary token-ID mismatch on 'O'+'K' vs <[3925]> still throws", threw);
                }
            }

            // F4: a single text token (" <", ID 366) spanning a literal prefix and the start of a
            // control marker must be recognized as a false control marker and rolled back cleanly;
            // a subsequent space + real control ID 151644 must trigger and enforce '{'.
            {
                const std::vector<llama_token> false_marker_ids = { 366, 91, 318, 62, 2468, 91, 29 };
                std::string decoded_false;
                for (const auto id : false_marker_ids) {
                    decoded_false += common_token_to_piece(qvocab, id, true);
                }
                t.assert_equal("F4 ordinary tokens spell ' <|im_start|>'", " <|im_start|>", decoded_false);
                t.assert_equal("F4 token 366 spans leading space and '<'", " <", common_token_to_piece(qvocab, 366, true));

                const auto qspace_ids  = common_tokenize(qvocab, " ", false, false);
                const auto qlbrace_ids = common_tokenize(qvocab, "{", false, false);
                const auto qx_ids      = common_tokenize(qvocab, "x", false, false);
                if (t.assert_equal("qwen2 single space token", 1u, qspace_ids.size()) &&
                    t.assert_equal("qwen2 single '{' token", 1u, qlbrace_ids.size()) &&
                    t.assert_equal("qwen2 single 'x' token", 1u, qx_ids.size())) {
                    const char * f4_grammar   = "root ::= \" \" <[151644]> \"{\"";
                    const char * f4_patterns[] = { " <\\|im_start\\|>" };
                    sampler_ptr smpl_f4(
                        llama_sampler_init_grammar_lazy_patterns(
                            qvocab, f4_grammar, "root",
                            f4_patterns, 1, nullptr, 0),
                        llama_sampler_free);
                    if (t.assert_true("F4 boundary-token sampler created", smpl_f4 != nullptr)) {
                        bool ordinary_ok = true;
                        for (const auto id : false_marker_ids) {
                            try {
                                llama_sampler_accept(smpl_f4.get(), id);
                            } catch (const std::exception &) {
                                ordinary_ok = false;
                                break;
                            }
                        }
                        if (t.assert_true("F4 boundary-spanning ordinary ' <|im_start|>' rolls back without error", ordinary_ok)) {
                            t.assert_true("F4 stays unconstrained (allows EOS) after ordinary ' <|im_start|>'",
                                sampler_allowed(smpl_f4.get(), qeos));

                            bool real_ok = true;
                            try {
                                llama_sampler_accept(smpl_f4.get(), qspace_ids[0]);
                                llama_sampler_accept(smpl_f4.get(), im_start_id);
                            } catch (const std::exception &) {
                                real_ok = false;
                            }
                            if (t.assert_true("F4 accepts subsequent space + real control <|im_start|>", real_ok)) {
                                t.assert_true("F4 enforces '{' after space + real <|im_start|>",
                                    sampler_allowed(smpl_f4.get(), qlbrace_ids[0]));
                                t.assert_true("F4 rejects EOS before '{'", !sampler_allowed(smpl_f4.get(), qeos));
                                t.assert_true("F4 rejects 'x' before '{'", !sampler_allowed(smpl_f4.get(), qx_ids[0]));
                            }
                        }
                    }
                }
            }
        }
    });
}

