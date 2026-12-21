#include "llama-grammar.h"

#include "llama-impl.h"
#include "llama-vocab.h"
#include "llama-sampler.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <set>
#include <stdexcept>

#define MAX_REPETITION_THRESHOLD 2000
//
// helpers
//

// NOTE: assumes valid utf8 (but checks for overrun)
static std::pair<uint32_t, const char *> decode_utf8(const char * src) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    uint8_t  first_byte = static_cast<uint8_t>(*src);
    uint8_t  highbits   = first_byte >> 4;
    int      len        = lookup[highbits];
    uint8_t  mask       = (1 << (8 - len)) - 1;
    uint32_t value      = first_byte & mask;
    const char * end    = src + len; // may overrun!
    const char * pos    = src + 1;
    for ( ; pos < end && *pos; pos++) {
        value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
    }
    return std::make_pair(value, pos);
}

static std::pair<std::vector<uint32_t>, llama_partial_utf8> decode_utf8(
        const std::string & src,
        llama_partial_utf8 partial_start) {
    static const int      lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4 };
    const char          * pos      = src.c_str();
    std::vector<uint32_t> code_points;

    // common english strings have the same number of codepoints and bytes. `+ 1` for the terminating 0.
    code_points.reserve(src.size() + 1);
    uint32_t value    = partial_start.value;
    int      n_remain = partial_start.n_remain;

    // continue previous decode, if applicable
    while (*pos != 0 && n_remain > 0) {
        uint8_t next_byte = static_cast<uint8_t>(*pos);
        if ((next_byte >> 6) != 2) {
            // invalid sequence, abort
            code_points.push_back(0);
            return std::make_pair(std::move(code_points), llama_partial_utf8{ 0, -1 });
        }
        value = (value << 6) + (next_byte & 0x3F);
        ++pos;
        --n_remain;
    }

    if (partial_start.n_remain > 0 && n_remain == 0) {
        code_points.push_back(value);
    }

    // decode any subsequent utf-8 sequences, which may end in an incomplete one
    while (*pos != 0) {
        uint8_t first_byte = static_cast<uint8_t>(*pos);
        uint8_t highbits   = first_byte >> 4;
        n_remain   = lookup[highbits] - 1;

        if (n_remain < 0) {
            // invalid sequence, abort
            code_points.clear();
            code_points.push_back(0);
            return std::make_pair(std::move(code_points), llama_partial_utf8{ 0, n_remain });
        }

        uint8_t mask  = (1 << (7 - n_remain)) - 1;
        value = first_byte & mask;

        ++pos;
        while (*pos != 0 && n_remain > 0) {
            value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
            ++pos;
            --n_remain;
        }
        if (n_remain == 0) {
            code_points.push_back(value);
        }
    }
    code_points.push_back(0);

    return std::make_pair(std::move(code_points), llama_partial_utf8{ value, n_remain });
}

static std::vector<std::pair<uint32_t, size_t>> decode_utf8_with_offsets(
        const std::string & src,
        llama_partial_utf8 partial_start) {
    static const int lookup[] = { 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4 };
    const char * base = src.c_str();
    const char * pos  = base;
    std::vector<std::pair<uint32_t, size_t>> code_points;
    code_points.reserve(src.size());

    uint32_t value    = partial_start.value;
    int      n_remain = partial_start.n_remain;

    while (*pos != 0 && n_remain > 0) {
        uint8_t next_byte = static_cast<uint8_t>(*pos);
        if ((next_byte >> 6) != 2) {
            return {};
        }
        value = (value << 6) + (next_byte & 0x3F);
        ++pos;
        --n_remain;
    }

    if (partial_start.n_remain > 0 && n_remain == 0) {
        code_points.emplace_back(value, 0);
    }

    while (*pos != 0) {
        const size_t cp_offset = (size_t) (pos - base);
        uint8_t first_byte = static_cast<uint8_t>(*pos);
        uint8_t highbits   = first_byte >> 4;
        n_remain = lookup[highbits] - 1;

        if (n_remain < 0) {
            return {};
        }

        uint8_t mask = (1 << (7 - n_remain)) - 1;
        value = first_byte & mask;

        ++pos;
        while (*pos != 0 && n_remain > 0) {
            value = (value << 6) + (static_cast<uint8_t>(*pos) & 0x3F);
            ++pos;
            --n_remain;
        }
        if (n_remain == 0) {
            code_points.emplace_back(value, cp_offset);
        }
    }

    return code_points;
}

static bool is_digit_char(char c) {
    return '0' <= c && c <= '9';
}

static bool is_word_char(char c) {
    return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || c == '-' || is_digit_char(c);
}

static std::pair<uint32_t, const char *> parse_hex(const char * src, int size) {
    const char * pos   = src;
    const char * end   = src + size;
    uint32_t     value = 0;
    for ( ; pos < end && *pos; pos++) {
        value <<= 4;
        char c = *pos;
        if ('a' <= c && c <= 'f') {
            value += c - 'a' + 10;
        } else if ('A' <= c && c <= 'F') {
            value += c - 'A' + 10;
        } else if ('0' <= c && c <= '9') {
            value += c - '0';
        } else {
            break;
        }
    }
    if (pos != end) {
        throw std::runtime_error("expecting " + std::to_string(size) + " hex chars at " + src);
    }
    return std::make_pair(value, pos);
}

static const char * parse_space(const char * src, bool newline_ok) {
    const char * pos = src;
    while (*pos == ' ' || *pos == '\t' || *pos == '#' ||
            (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') {
                pos++;
            }
        } else {
            pos++;
        }
    }
    return pos;
}

static const char * parse_name(const char * src) {
    const char * pos = src;
    while (is_word_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting name at ") + src);
    }
    return pos;
}

static const char * parse_int(const char * src) {
    const char * pos = src;
    while (is_digit_char(*pos)) {
        pos++;
    }
    if (pos == src) {
        throw std::runtime_error(std::string("expecting integer at ") + src);
    }
    return pos;
}

static std::pair<uint32_t, const char *> parse_char(const char * src) {
    if (*src == '\\') {
        switch (src[1]) {
            case 'x': return parse_hex(src + 2, 2);
            case 'u': return parse_hex(src + 2, 4);
            case 'U': return parse_hex(src + 2, 8);
            case 't': return std::make_pair('\t', src + 2);
            case 'r': return std::make_pair('\r', src + 2);
            case 'n': return std::make_pair('\n', src + 2);
            case '\\':
            case '"':
            case '[':
            case ']':
                      return std::make_pair(src[1], src + 2);
            default:
                      throw std::runtime_error(std::string("unknown escape at ") + src);
        }
    } else if (*src) {
        return decode_utf8(src);
    }
    throw std::runtime_error("unexpected end of input");
}

static std::pair<uint32_t, const char *> parse_token(const llama_vocab * vocab, const char * src) {
    const char * pos = src;
    if (*pos != '<') {
        throw std::runtime_error(std::string("expecting '<' at ") + pos);
    }
    pos++;

    // Parse <[id]>
    if (*pos == '[') {
        pos++;
        const char * int_end = parse_int(pos);
        uint32_t token_id = std::stoul(std::string(pos, int_end - pos));
        pos = int_end;
        if (*pos != ']') {
            throw std::runtime_error(std::string("expecting ']' at ") + pos);
        }
        pos++;
        if (*pos != '>') {
            throw std::runtime_error(std::string("expecting '>' at ") + pos);
        }
        pos++;
        return std::make_pair(token_id, pos);
    }

    if (vocab == nullptr) {
        throw std::runtime_error(std::string("no vocab to parse token at ") + src);
    }

    // Parse <token> and tokenize to obtain the token id
    while (*pos != 0 && *pos != '>') {
        pos++;
    }
    if (*pos != '>') {
        throw std::runtime_error(std::string("expecting '>' at ") + pos);
    }
    pos++;

    llama_token tokens[2];
    int32_t n_tokens = vocab->tokenize(src, static_cast<int32_t>(pos - src), tokens, 2, false, true);
    if (n_tokens != 1) {
        // must tokenize to exactly 1 token
        throw std::runtime_error("invalid token '" + std::string(src, pos - src) + "'");
    }
    return std::make_pair(tokens[0], pos);
}

static void print_grammar_char(FILE * file, uint32_t c) {
    if (0x20 <= c && c <= 0x7f) {
        fprintf(file, "%c", static_cast<char>(c));
    } else {
        // cop out of encoding UTF-8
        fprintf(file, "<U+%04X>", c);
    }
}

static bool is_char_element(llama_grammar_element elem) {
    switch (elem.type) {
        case LLAMA_GRETYPE_CHAR:           return true;
        case LLAMA_GRETYPE_CHAR_NOT:       return true;
        case LLAMA_GRETYPE_CHAR_ALT:       return true;
        case LLAMA_GRETYPE_CHAR_RNG_UPPER: return true;
        case LLAMA_GRETYPE_CHAR_ANY:       return true;
        default:                           return false;
    }
}

static void print_rule_binary(FILE * file, const llama_grammar_rule & rule) {
    for (auto elem : rule) {
        switch (elem.type) {
            case LLAMA_GRETYPE_END:            fprintf(file, "END");            break;
            case LLAMA_GRETYPE_ALT:            fprintf(file, "ALT");            break;
            case LLAMA_GRETYPE_RULE_REF:       fprintf(file, "RULE_REF");       break;
            case LLAMA_GRETYPE_CHAR:           fprintf(file, "CHAR");           break;
            case LLAMA_GRETYPE_CHAR_NOT:       fprintf(file, "CHAR_NOT");       break;
            case LLAMA_GRETYPE_CHAR_RNG_UPPER: fprintf(file, "CHAR_RNG_UPPER"); break;
            case LLAMA_GRETYPE_CHAR_ALT:       fprintf(file, "CHAR_ALT");       break;
            case LLAMA_GRETYPE_CHAR_ANY:       fprintf(file, "CHAR_ANY");       break;
            case LLAMA_GRETYPE_TOKEN:          fprintf(file, "TOKEN");          break;
            case LLAMA_GRETYPE_TOKEN_NOT:      fprintf(file, "TOKEN_NOT");      break;
        }
        switch (elem.type) {
            case LLAMA_GRETYPE_END:
            case LLAMA_GRETYPE_ALT:
            case LLAMA_GRETYPE_RULE_REF:
                fprintf(file, "(%u) ", elem.value);
                break;
            case LLAMA_GRETYPE_CHAR:
            case LLAMA_GRETYPE_CHAR_NOT:
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:
            case LLAMA_GRETYPE_CHAR_ALT:
            case LLAMA_GRETYPE_CHAR_ANY:
                fprintf(file, "(\"");
                print_grammar_char(file, elem.value);
                fprintf(file, "\") ");
                break;
            case LLAMA_GRETYPE_TOKEN:
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
            case LLAMA_GRETYPE_TOKEN_NOT:
                fprintf(file, "!");
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
        }
    }
    fprintf(file, "\n");
}

static void print_rule(
        FILE     * file,
        uint32_t   rule_id,
        const llama_grammar_rule & rule,
        const std::map<uint32_t, std::string> & symbol_id_names) {
    if (rule.empty() || rule.back().type != LLAMA_GRETYPE_END) {
        throw std::runtime_error(
            "malformed rule, does not end with LLAMA_GRETYPE_END: " + std::to_string(rule_id));
    }
    fprintf(file, "%s ::= ", symbol_id_names.at(rule_id).c_str());
    for (size_t i = 0, end = rule.size() - 1; i < end; i++) {
        llama_grammar_element elem = rule[i];
        switch (elem.type) {
            case LLAMA_GRETYPE_END:
                throw std::runtime_error(
                    "unexpected end of rule: " + std::to_string(rule_id) + "," +
                    std::to_string(i));
            case LLAMA_GRETYPE_ALT:
                fprintf(file, "| ");
                break;
            case LLAMA_GRETYPE_RULE_REF:
                fprintf(file, "%s ", symbol_id_names.at(elem.value).c_str());
                break;
            case LLAMA_GRETYPE_CHAR:
                fprintf(file, "[");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_NOT:
                fprintf(file, "[^");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_RNG_UPPER:
                if (i == 0 || !is_char_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_CHAR_RNG_UPPER without preceding char: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                fprintf(file, "-");
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_ALT:
                if (i == 0 || !is_char_element(rule[i - 1])) {
                    throw std::runtime_error(
                        "LLAMA_GRETYPE_CHAR_ALT without preceding char: " +
                        std::to_string(rule_id) + "," + std::to_string(i));
                }
                print_grammar_char(file, elem.value);
                break;
            case LLAMA_GRETYPE_CHAR_ANY:
                fprintf(file, ".");
                break;
            case LLAMA_GRETYPE_TOKEN:
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
            case LLAMA_GRETYPE_TOKEN_NOT:
                fprintf(file, "!");
                fprintf(file, "<[");
                fprintf(file, "%u", elem.value);
                fprintf(file, "]> ");
                break;
        }
        if (is_char_element(elem)) {
            switch (rule[i + 1].type) {
                case LLAMA_GRETYPE_CHAR_ALT:
                case LLAMA_GRETYPE_CHAR_RNG_UPPER:
                case LLAMA_GRETYPE_CHAR_ANY:
                    break;
                default:
                    fprintf(file, "] ");
            }
        }
    }
    fprintf(file, "\n");
}

//
// Regex utilities
//

static llama_grammar_trigger_match llama_grammar_regex_find_match_from(
        const std::string & input,
        const std::regex  & regex,
        bool                is_full_anchored,
        size_t              search_offset) {
    auto make_match = [search_offset](const std::smatch & match) -> llama_grammar_trigger_match {
        // get from the first matched capturing group to the end of the string
        size_t start         = std::string::npos;
        size_t winning_group = 0;
        for (auto i = 1u; i < match.size(); i++) {
            if (match.length(i) > 0) {
                start         = search_offset + (size_t) match.position(i);
                winning_group = i;
                break;
            }
        }
        const size_t full_match_pos = search_offset + (size_t) match.position(0);
        if (start == std::string::npos) {
            start = full_match_pos;
        }
        const size_t end = full_match_pos + (size_t) match.length(0);
        return { start, end, full_match_pos, winning_group };
    };

    if (is_full_anchored) {
        if (search_offset > 0) {
            return {};
        }
        // match against the entire input
        std::smatch match;
        if (std::regex_match(input, match, regex)) {
            return make_match(match);
        }
    }

    if (search_offset > input.size()) {
        return {};
    }

    // search anywhere from search_offset
    std::smatch match;
    const auto flags = search_offset > 0 ? std::regex_constants::match_not_bol : std::regex_constants::match_default;
    if (std::regex_search(input.cbegin() + search_offset, input.cend(), match, regex, flags)) {
        return make_match(match);
    }

    return {};
}

// Direct 3-state ECMA-262 backtracking evaluator for lazy grammar trigger patterns.
// Runs ONLY when an unmodified std::regex match returned an excluded replay start,
// evaluating the exact unmodified trigger_buffer bytes in exact ECMAScript traversal
// order while backtracking past excluded replay starts (per make_match rules).
struct llama_grammar_regex_ast {
    enum node_kind {
        NODE_ALT,
        NODE_CONCAT,
        NODE_QUANT,
        NODE_GROUP,
        NODE_CHAR_CLASS,
        NODE_ANCHOR,
        NODE_BACKREF,
        NODE_ATOM,
    };

    enum group_kind {
        GROUP_CAP,
        GROUP_NONCAP,
        GROUP_POS_LOOKAHEAD,
        GROUP_NEG_LOOKAHEAD,
    };

    enum class match_result {
        nomatch,
        excluded,
        matched,
        exhausted,
    };

    struct cap_span {
        size_t start   = 0;
        size_t end     = 0;
        bool   matched = false;

        bool operator==(const cap_span & o) const {
            return matched == o.matched && (!matched || (start == o.start && end == o.end));
        }
    };

    using cap_vec = std::vector<cap_span>;
    using cont_fn = std::function<match_result(size_t, cap_vec &)>;

    struct eval_ctx {
        const std::string      & input;
        const std::set<size_t> * rejected_starts;
        size_t                 & steps;
        size_t                   max_steps;
    };

    static constexpr int    QUANT_UNBOUNDED = -1;
    static constexpr size_t MAX_EVAL_STEPS  = 1000000;

    struct node {
        node_kind             kind               = NODE_CONCAT;
        group_kind            gkind              = GROUP_NONCAP;
        size_t                group_id           = 0; // 1-based for GROUP_CAP
        int                   qmin               = 0;
        int                   qmax               = 0; // QUANT_UNBOUNDED for unbounded
        bool                  qlazy              = false;
        bool                  is_single_byte     = false; // true for capture-free single-byte matchers (atom/class/noncap/alt)
        bool                  can_prune_excluded = false; // true for GROUP_CAP outside repeats/enclosing caps/lookaheads
        size_t                backref_id         = 0; // 1-based for NODE_BACKREF
        std::string           text;
        std::array<bool, 256> char_mask {};
        std::vector<size_t>   children;
        std::vector<size_t>   contained_caps;
    };

    std::vector<node> nodes;
    size_t            root       = 0;
    size_t            n_captures = 0;
    bool              valid      = false;

    static bool is_hex_digit(char c) {
        return ('0' <= c && c <= '9') || ('a' <= c && c <= 'f') || ('A' <= c && c <= 'F');
    }

    static bool is_ascii_alpha(char c) {
        return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z');
    }

    static bool is_word_byte(unsigned char b) {
        return ('a' <= b && b <= 'z') || ('A' <= b && b <= 'Z') || ('0' <= b && b <= '9') || b == '_';
    }

    static bool compile_regex_byte_mask(const std::string & expr, std::array<bool, 256> & mask) {
        mask.fill(false);
        try {
            const std::regex rx(expr, std::regex::ECMAScript);
            std::string s(1, '\0');
            for (int b = 0; b < 256; ++b) {
                s[0] = (char) (unsigned char) b;
                mask[(unsigned char) b] = std::regex_match(s, rx);
            }
            return true;
        } catch (const std::regex_error &) {
            return false;
        }
    }

    static bool compile_atom_mask(const std::string & text, std::array<bool, 256> & mask) {
        mask.fill(false);
        if (text.empty()) {
            return false;
        }
        if (text.size() == 1 && text[0] != '.') {
            mask[(unsigned char) text[0]] = true;
            return true;
        }
        return compile_regex_byte_mask(text, mask);
    }

    static bool compile_char_class_mask(const std::string & text, std::array<bool, 256> & mask) {
        if (text.size() < 2 || text.front() != '[' || text.back() != ']') {
            return false;
        }
        return compile_regex_byte_mask(text, mask);
    }

    size_t add_node(node n) {
        const size_t idx = nodes.size();
        nodes.push_back(std::move(n));
        return idx;
    }

    void collect_contained_caps(size_t idx) {
        auto & n = nodes[idx];
        n.contained_caps.clear();
        if (n.kind == NODE_GROUP && n.gkind == GROUP_CAP) {
            n.contained_caps.push_back(n.group_id);
        }
        for (const size_t c : n.children) {
            collect_contained_caps(c);
            const auto & child_caps = nodes[c].contained_caps;
            n.contained_caps.insert(n.contained_caps.end(), child_caps.begin(), child_caps.end());
        }
    }

    void mark_prune_flags(size_t idx, bool in_repeat, bool in_cap) {
        auto & n = nodes[idx];
        if (n.kind == NODE_GROUP) {
            if (n.gkind == GROUP_CAP) {
                n.can_prune_excluded = !in_repeat && !in_cap;
                mark_prune_flags(n.children[0], in_repeat, /* in_cap = */ true);
                return;
            }
            if (n.gkind == GROUP_NEG_LOOKAHEAD) {
                return;
            }
            mark_prune_flags(n.children[0], in_repeat, in_cap);
            return;
        }
        if (n.kind == NODE_QUANT) {
            const bool child_repeat = in_repeat || (n.qmax == QUANT_UNBOUNDED || n.qmax > 1);
            mark_prune_flags(n.children[0], child_repeat, in_cap);
            return;
        }
        for (const size_t c : n.children) {
            mark_prune_flags(c, in_repeat, in_cap);
        }
    }

    bool always_starts_at_bol(size_t idx) const {
        const auto & n = nodes[idx];
        switch (n.kind) {
            case NODE_ANCHOR:
                return n.text == "^";
            case NODE_CONCAT:
                return !n.children.empty() && always_starts_at_bol(n.children.front());
            case NODE_ALT:
                if (n.children.empty()) {
                    return false;
                }
                for (const size_t b : n.children) {
                    if (!always_starts_at_bol(b)) {
                        return false;
                    }
                }
                return true;
            case NODE_GROUP:
                return (n.gkind == GROUP_CAP || n.gkind == GROUP_NONCAP) && always_starts_at_bol(n.children[0]);
            case NODE_QUANT:
                return n.qmin >= 1 && always_starts_at_bol(n.children[0]);
            default:
                return false;
        }
    }

    bool always_ends_at_eol(size_t idx) const {
        const auto & n = nodes[idx];
        switch (n.kind) {
            case NODE_ANCHOR:
                return n.text == "$";
            case NODE_CONCAT:
                return !n.children.empty() && always_ends_at_eol(n.children.back());
            case NODE_ALT:
                if (n.children.empty()) {
                    return false;
                }
                for (const size_t b : n.children) {
                    if (!always_ends_at_eol(b)) {
                        return false;
                    }
                }
                return true;
            case NODE_GROUP:
                return (n.gkind == GROUP_CAP || n.gkind == GROUP_NONCAP) && always_ends_at_eol(n.children[0]);
            case NODE_QUANT:
                return n.qmin >= 1 && always_ends_at_eol(n.children[0]);
            default:
                return false;
        }
    }

    bool parse(const std::string & src) {
        nodes.clear();
        n_captures = 0;
        valid      = true;
        size_t pos = 0;
        root = parse_alt(src, pos);
        if (!valid || pos != src.size()) {
            valid = false;
            return false;
        }
        // Reclassify numeric escapes > n_captures and precompile byte masks.
        for (auto & n : nodes) {
            if (n.kind == NODE_BACKREF && n.backref_id > n_captures) {
                n.kind       = NODE_ATOM;
                n.backref_id = 0;
            }
            if (n.kind == NODE_ATOM) {
                if (!compile_atom_mask(n.text, n.char_mask)) {
                    valid = false;
                    return false;
                }
                n.is_single_byte = true;
            } else if (n.kind == NODE_CHAR_CLASS) {
                if (!compile_char_class_mask(n.text, n.char_mask)) {
                    valid = false;
                    return false;
                }
                n.is_single_byte = true;
            }
        }
        collect_contained_caps(root);
        compute_single_byte_masks(root);
        // Only disable early exclusion pruning when a capturing positive lookahead exists;
        // capture-free positive lookaheads commit on first success and never distinguish
        // nomatch from excluded on retries.
        bool has_capturing_positive_lookahead = false;
        for (const auto & n : nodes) {
            if (n.kind == NODE_GROUP && n.gkind == GROUP_POS_LOOKAHEAD &&
                !nodes[n.children[0]].contained_caps.empty()) {
                has_capturing_positive_lookahead = true;
                break;
            }
        }
        if (!has_capturing_positive_lookahead) {
            mark_prune_flags(root, /* in_repeat = */ false, /* in_cap = */ false);
        }
        return true;
    }

    void compute_single_byte_masks(size_t idx) {
        auto & n = nodes[idx];
        for (const size_t c : n.children) {
            compute_single_byte_masks(c);
        }
        if (n.kind == NODE_GROUP && n.gkind == GROUP_NONCAP && nodes[n.children[0]].is_single_byte) {
            n.char_mask      = nodes[n.children[0]].char_mask;
            n.is_single_byte = true;
        } else if (n.kind == NODE_ALT && !n.children.empty()) {
            bool all_single = true;
            for (const size_t b : n.children) {
                if (!nodes[b].is_single_byte) {
                    all_single = false;
                    break;
                }
            }
            if (all_single) {
                n.char_mask.fill(false);
                for (const size_t b : n.children) {
                    for (int i = 0; i < 256; ++i) {
                        if (nodes[b].char_mask[i]) {
                            n.char_mask[i] = true;
                        }
                    }
                }
                n.is_single_byte = true;
            }
        }
    }

    size_t parse_alt(const std::string & src, size_t & pos) {
        std::vector<size_t> branches;
        branches.push_back(parse_concat(src, pos));
        while (valid && pos < src.size() && src[pos] == '|') {
            ++pos;
            branches.push_back(parse_concat(src, pos));
        }
        if (branches.size() == 1) {
            return branches[0];
        }
        node n;
        n.kind     = NODE_ALT;
        n.children = std::move(branches);
        return add_node(std::move(n));
    }

    size_t parse_concat(const std::string & src, size_t & pos) {
        std::vector<size_t> items;
        while (valid && pos < src.size() && src[pos] != '|' && src[pos] != ')') {
            size_t term = parse_atom(src, pos);
            if (!valid) {
                return 0;
            }
            if (nodes[term].kind != NODE_ANCHOR) {
                int  qmin  = 0;
                int  qmax  = 0;
                bool qlazy = false;
                if (try_parse_quantifier(src, pos, qmin, qmax, qlazy)) {
                    node q;
                    q.kind     = NODE_QUANT;
                    q.qmin     = qmin;
                    q.qmax     = qmax;
                    q.qlazy    = qlazy;
                    q.children = { term };
                    term = add_node(std::move(q));
                }
            }
            items.push_back(term);
        }
        if (items.size() == 1) {
            return items[0];
        }
        node n;
        n.kind     = NODE_CONCAT;
        n.children = std::move(items);
        return add_node(std::move(n));
    }

    bool try_parse_quantifier(const std::string & src, size_t & pos, int & qmin, int & qmax, bool & qlazy) {
        if (pos >= src.size()) {
            return false;
        }
        const size_t saved = pos;
        const char c = src[pos];
        if (c == '*') {
            qmin = 0;
            qmax = QUANT_UNBOUNDED;
            ++pos;
        } else if (c == '+') {
            qmin = 1;
            qmax = QUANT_UNBOUNDED;
            ++pos;
        } else if (c == '?') {
            qmin = 0;
            qmax = 1;
            ++pos;
        } else if (c == '{') {
            ++pos;
            auto parse_uint = [&](int & out) -> bool {
                if (pos >= src.size() || !is_digit_char(src[pos])) {
                    return false;
                }
                long long val = 0;
                while (pos < src.size() && is_digit_char(src[pos])) {
                    val = val * 10 + (src[pos] - '0');
                    if (val > 1000000) {
                        return false;
                    }
                    ++pos;
                }
                out = (int) val;
                return true;
            };
            if (!parse_uint(qmin)) {
                pos = saved;
                return false;
            }
            if (pos < src.size() && src[pos] == '}') {
                qmax = qmin;
                ++pos;
            } else if (pos < src.size() && src[pos] == ',') {
                ++pos;
                if (pos < src.size() && src[pos] == '}') {
                    qmax = QUANT_UNBOUNDED;
                    ++pos;
                } else if (parse_uint(qmax) && pos < src.size() && src[pos] == '}' && qmax >= qmin) {
                    ++pos;
                } else {
                    pos = saved;
                    return false;
                }
            } else {
                pos = saved;
                return false;
            }
        } else {
            return false;
        }

        qlazy = false;
        if (pos < src.size() && src[pos] == '?') {
            qlazy = true;
            ++pos;
        }
        return true;
    }

    size_t parse_atom(const std::string & src, size_t & pos) {
        const char c = src[pos];
        if (c == '^' || c == '$') {
            node n;
            n.kind = NODE_ANCHOR;
            n.text.assign(1, c);
            ++pos;
            return add_node(std::move(n));
        }
        if (c == '[') {
            const size_t start = pos++;
            bool escaped = false;
            while (pos < src.size()) {
                const char ch = src[pos++];
                if (escaped) {
                    escaped = false;
                    continue;
                }
                if (ch == '\\') {
                    escaped = true;
                    continue;
                }
                if (ch == '[' && pos < src.size() && (src[pos] == ':' || src[pos] == '=' || src[pos] == '.')) {
                    // POSIX bracket sub-expression ([:class:], [=equiv=], [.coll.]):
                    // consume through matching delim + ']' so the inner ']' does not close the outer class.
                    const char delim = src[pos];
                    size_t j = pos + 1;
                    while (j < src.size() && src[j] != ']') {
                        if (src[j] == delim && j + 1 < src.size() && src[j + 1] == ']') {
                            pos = j + 2;
                            break;
                        }
                        ++j;
                    }
                    continue;
                }
                if (ch == ']') {
                    node n;
                    n.kind = NODE_CHAR_CLASS;
                    n.text = src.substr(start, pos - start);
                    return add_node(std::move(n));
                }
            }
            valid = false;
            return 0;
        }
        if (c == '(') {
            ++pos;
            group_kind gk = GROUP_CAP;
            size_t gid    = 0;
            if (pos < src.size() && src[pos] == '?') {
                ++pos;
                if (pos >= src.size()) {
                    valid = false;
                    return 0;
                }
                if (src[pos] == ':') {
                    gk = GROUP_NONCAP;
                    ++pos;
                } else if (src[pos] == '=') {
                    gk = GROUP_POS_LOOKAHEAD;
                    ++pos;
                } else if (src[pos] == '!') {
                    gk = GROUP_NEG_LOOKAHEAD;
                    ++pos;
                } else {
                    valid = false;
                    return 0;
                }
            } else {
                gid = ++n_captures;
            }
            const size_t child = parse_alt(src, pos);
            if (!valid || pos >= src.size() || src[pos] != ')') {
                valid = false;
                return 0;
            }
            ++pos;
            node n;
            n.kind     = NODE_GROUP;
            n.gkind    = gk;
            n.group_id = gid;
            n.children = { child };
            return add_node(std::move(n));
        }
        if (c == '\\') {
            if (pos + 1 >= src.size()) {
                valid = false;
                return 0;
            }
            const char next = src[pos + 1];
            if (next == 'b' || next == 'B') {
                node n;
                n.kind = NODE_ANCHOR;
                n.text = src.substr(pos, 2);
                pos += 2;
                return add_node(std::move(n));
            }
            if (next >= '1' && next <= '9') {
                const size_t start = pos;
                pos += 2;
                size_t ref = (size_t) (next - '0');
                while (pos < src.size() && is_digit_char(src[pos])) {
                    ref = ref * 10 + (size_t) (src[pos] - '0');
                    ++pos;
                }
                node n;
                n.kind       = NODE_BACKREF;
                n.backref_id = ref;
                n.text       = src.substr(start, pos - start);
                return add_node(std::move(n));
            }
            size_t len = 2;
            if (next == 'x' && pos + 3 < src.size() && is_hex_digit(src[pos + 2]) && is_hex_digit(src[pos + 3])) {
                len = 4;
            } else if (next == 'u' && pos + 5 < src.size() &&
                       is_hex_digit(src[pos + 2]) && is_hex_digit(src[pos + 3]) &&
                       is_hex_digit(src[pos + 4]) && is_hex_digit(src[pos + 5])) {
                len = 6;
            } else if (next == 'c' && pos + 2 < src.size() && is_ascii_alpha(src[pos + 2])) {
                len = 3;
            }
            node n;
            n.kind = NODE_ATOM;
            n.text = src.substr(pos, len);
            pos += len;
            return add_node(std::move(n));
        }
        node n;
        n.kind = NODE_ATOM;
        n.text.assign(1, c);
        ++pos;
        return add_node(std::move(n));
    }

    bool match_anchor(const node & n, const std::string & input, size_t pos) const {
        if (n.text == "^") {
            return pos == 0;
        }
        if (n.text == "$") {
            return pos == input.size();
        }
        if (n.text == "\\b" || n.text == "\\B") {
            const bool prev_w = (pos > 0) && is_word_byte((unsigned char) input[pos - 1]);
            const bool curr_w = (pos < input.size()) && is_word_byte((unsigned char) input[pos]);
            return (n.text == "\\b") ? (prev_w != curr_w) : (prev_w == curr_w);
        }
        return false;
    }

    match_result eval(
            size_t          idx,
            size_t          pos,
            cap_vec       & caps,
            const cont_fn & cont,
            eval_ctx      & ctx) const {
        if (++ctx.steps > ctx.max_steps) {
            return match_result::exhausted;
        }

        const std::string & input = ctx.input;
        const auto & n = nodes[idx];
        if (n.is_single_byte) {
            if (pos < input.size() && n.char_mask[(unsigned char) input[pos]]) {
                return cont(pos + 1, caps);
            }
            return match_result::nomatch;
        }
        switch (n.kind) {
            case NODE_ATOM:
            case NODE_CHAR_CLASS:
                if (pos < input.size() && n.char_mask[(unsigned char) input[pos]]) {
                    return cont(pos + 1, caps);
                }
                return match_result::nomatch;

            case NODE_ANCHOR:
                return match_anchor(n, input, pos) ? cont(pos, caps) : match_result::nomatch;

            case NODE_BACKREF: {
                const auto & sp = caps[n.backref_id];
                if (!sp.matched) {
                    return cont(pos, caps);
                }
                const size_t len = sp.end - sp.start;
                if (pos + len <= input.size() && input.compare(pos, len, input, sp.start, len) == 0) {
                    return cont(pos + len, caps);
                }
                return match_result::nomatch;
            }

            case NODE_CONCAT: {
                auto eval_seq = [&](auto & self, size_t ci, size_t cur_pos, cap_vec & cur_caps) -> match_result {
                    // Advance iteratively over non-branching single-byte matchers and anchors.
                    while (ci < n.children.size()) {
                        const auto & ch = nodes[n.children[ci]];
                        if (ch.is_single_byte) {
                            if (cur_pos >= input.size() || !ch.char_mask[(unsigned char) input[cur_pos]]) {
                                return match_result::nomatch;
                            }
                            ++cur_pos;
                            ++ci;
                            continue;
                        }
                        if (ch.kind == NODE_ANCHOR) {
                            if (!match_anchor(ch, input, cur_pos)) {
                                return match_result::nomatch;
                            }
                            ++ci;
                            continue;
                        }
                        break;
                    }
                    if (ci == n.children.size()) {
                        return cont(cur_pos, cur_caps);
                    }
                    return eval(n.children[ci], cur_pos, cur_caps,
                        [&](size_t next_pos, cap_vec & next_caps) -> match_result {
                            return self(self, ci + 1, next_pos, next_caps);
                        }, ctx);
                };
                return eval_seq(eval_seq, 0, pos, caps);
            }

            case NODE_ALT: {
                bool saw_excluded = false;
                for (const size_t branch : n.children) {
                    cap_vec branch_caps = caps;
                    const auto r = eval(branch, pos, branch_caps, cont, ctx);
                    if (r == match_result::matched || r == match_result::exhausted) {
                        return r;
                    }
                    if (r == match_result::excluded) {
                        saw_excluded = true;
                    }
                }
                return saw_excluded ? match_result::excluded : match_result::nomatch;
            }

            case NODE_GROUP: {
                const size_t child = n.children[0];
                if (n.gkind == GROUP_NONCAP) {
                    return eval(child, pos, caps, cont, ctx);
                }
                if (n.gkind == GROUP_CAP) {
                    const size_t gid = n.group_id;
                    return eval(child, pos, caps,
                        [&](size_t end_pos, cap_vec & after_caps) -> match_result {
                            // Early prune when this group's non-empty match irrevocably fixes an
                            // already-rejected replay start (no enclosing repeat, enclosing capture,
                            // or lookahead can override or re-enter it).
                            if (n.can_prune_excluded && end_pos > pos &&
                                ctx.rejected_starts != nullptr && ctx.rejected_starts->count(pos) != 0) {
                                bool earlier_nonempty = false;
                                for (size_t j = 1; j < gid; ++j) {
                                    if (after_caps[j].matched && after_caps[j].end > after_caps[j].start) {
                                        earlier_nonempty = true;
                                        break;
                                    }
                                }
                                if (!earlier_nonempty) {
                                    return match_result::excluded;
                                }
                            }
                            cap_vec next_caps = after_caps;
                            next_caps[gid] = { pos, end_pos, true };
                            return cont(end_pos, next_caps);
                        }, ctx);
                }
                if (n.gkind == GROUP_POS_LOOKAHEAD) {
                    const auto & la_caps_list = nodes[child].contained_caps;
                    // A capture-free positive lookahead cannot alter pos or caps, so retrying
                    // it can never change the continuation result: commit on first success and
                    // propagate cont(pos, caps) once.
                    if (la_caps_list.empty()) {
                        cap_vec probe_caps = caps;
                        bool child_matched = false;
                        eval_ctx probe_ctx = { ctx.input, nullptr, ctx.steps, ctx.max_steps };
                        const auto pr = eval(child, pos, probe_caps,
                            [&](size_t, cap_vec &) -> match_result {
                                child_matched = true;
                                return match_result::matched;
                            }, probe_ctx);
                        if (pr == match_result::exhausted) {
                            return match_result::exhausted;
                        }
                        if (!child_matched) {
                            return match_result::nomatch;
                        }
                        return cont(pos, caps);
                    }

                    // Per ECMA-262 §21.2.2.8, a capturing positive lookahead commits on its first
                    // match when the outer continuation returns nomatch, and retries on excluded
                    // while deduplicating identical exported capture snapshots.
                    bool saw_excluded    = false;
                    bool la_stop_nomatch = false;
                    std::vector<cap_vec> excluded_snapshots;
                    cap_vec la_caps      = caps;
                    const auto res = eval(child, pos, la_caps,
                        [&](size_t /* la_end */, cap_vec & inner_caps) -> match_result {
                            cap_vec snap;
                            snap.reserve(la_caps_list.size());
                            for (const size_t cid : la_caps_list) {
                                snap.push_back(inner_caps[cid]);
                            }
                            if (std::find(excluded_snapshots.begin(), excluded_snapshots.end(), snap) != excluded_snapshots.end()) {
                                saw_excluded = true;
                                return match_result::excluded;
                            }
                            cap_vec outer_caps = inner_caps;
                            const auto r = cont(pos, outer_caps);
                            if (r == match_result::matched || r == match_result::exhausted) {
                                return r;
                            }
                            if (r == match_result::excluded) {
                                saw_excluded = true;
                                excluded_snapshots.push_back(std::move(snap));
                                return match_result::excluded;
                            }
                            la_stop_nomatch = true;
                            return match_result::matched; // unwind lookahead immediately
                        }, ctx);
                    if (res == match_result::exhausted) {
                        return match_result::exhausted;
                    }
                    if (la_stop_nomatch) {
                        return saw_excluded ? match_result::excluded : match_result::nomatch;
                    }
                    return res;
                }
                // GROUP_NEG_LOOKAHEAD: ignore rejected_starts and discard captures inside (?!...).
                cap_vec neg_caps   = caps;
                bool child_matched = false;
                eval_ctx neg_ctx   = { ctx.input, nullptr, ctx.steps, ctx.max_steps };
                const auto nr = eval(child, pos, neg_caps,
                    [&](size_t, cap_vec &) -> match_result {
                        child_matched = true;
                        return match_result::matched;
                    }, neg_ctx);
                if (nr == match_result::exhausted) {
                    return match_result::exhausted;
                }
                if (child_matched) {
                    return match_result::nomatch;
                }
                return cont(pos, caps);
            }

            case NODE_QUANT: {
                const size_t child = n.children[0];
                const auto & ch    = nodes[child];

                // Iterative O(1)-stack fast path for capture-free single-byte matchers
                // (.*, .*?, [ -~]*, [^<]*, [[:print:]]*?, [\s\S]*?, (?:.|\s)*, \s*, etc.).
                if (ch.is_single_byte) {
                    const size_t avail   = input.size() - pos;
                    const size_t max_lim = (n.qmax == QUANT_UNBOUNDED) ? avail : std::min<size_t>((size_t) n.qmax, avail);
                    size_t hi = 0;
                    while (hi < max_lim && ch.char_mask[(unsigned char) input[pos + hi]]) {
                        ++hi;
                    }
                    if (hi < (size_t) n.qmin) {
                        return match_result::nomatch;
                    }
                    bool saw_excluded = false;
                    if (n.qlazy) {
                        for (size_t rep = (size_t) n.qmin; rep <= hi; ++rep) {
                            cap_vec step_caps = caps;
                            const auto r = cont(pos + rep, step_caps);
                            if (r == match_result::matched || r == match_result::exhausted) {
                                return r;
                            }
                            if (r == match_result::excluded) {
                                saw_excluded = true;
                            }
                        }
                    } else {
                        for (size_t rep = hi + 1; rep-- > (size_t) n.qmin; ) {
                            cap_vec step_caps = caps;
                            const auto r = cont(pos + rep, step_caps);
                            if (r == match_result::matched || r == match_result::exhausted) {
                                return r;
                            }
                            if (r == match_result::excluded) {
                                saw_excluded = true;
                            }
                        }
                    }
                    return saw_excluded ? match_result::excluded : match_result::nomatch;
                }

                // For unbounded capture-free quantifiers (e.g. (?:.|\s)*), caps are invariant
                // across iterations, so once rep >= qmin each input position needs to be explored
                // at most once (turning O(2^N) ambiguous alternations into O(N)).
                const bool memoize = ch.contained_caps.empty() && n.qmax == QUANT_UNBOUNDED;
                std::vector<uint8_t> visited_unbounded;
                if (memoize) {
                    visited_unbounded.assign(input.size() + 1, 0);
                }

                // General ECMA-262 §21.2.2.5.1 quantifier backtracking.
                auto step = [&](auto & self, int rep, size_t cur_pos, cap_vec & cur_caps) -> match_result {
                    if (++ctx.steps > ctx.max_steps) {
                        return match_result::exhausted;
                    }
                    if (memoize && rep >= n.qmin) {
                        const uint8_t cached = visited_unbounded[cur_pos];
                        if (cached != 0) {
                            return cached == 2 ? match_result::excluded : match_result::nomatch;
                        }
                    }
                    const bool can_stop = (rep >= n.qmin);
                    const bool can_more = (n.qmax == QUANT_UNBOUNDED || rep < n.qmax);

                    auto try_more = [&]() -> match_result {
                        if (!can_more) {
                            return match_result::nomatch;
                        }
                        cap_vec iter_caps = cur_caps;
                        for (const size_t cid : ch.contained_caps) {
                            iter_caps[cid] = {};
                        }
                        return eval(child, cur_pos, iter_caps,
                            [&](size_t next_pos, cap_vec & after_caps) -> match_result {
                                if (rep >= n.qmin && next_pos == cur_pos) {
                                    return match_result::nomatch;
                                }
                                return self(self, rep + 1, next_pos, after_caps);
                            }, ctx);
                    };

                    auto try_stop = [&]() -> match_result {
                        if (!can_stop) {
                            return match_result::nomatch;
                        }
                        cap_vec stop_caps = cur_caps;
                        return cont(cur_pos, stop_caps);
                    };

                    bool saw_excluded = false;
                    const auto r1 = n.qlazy ? try_stop() : try_more();
                    if (r1 == match_result::matched || r1 == match_result::exhausted) {
                        return r1;
                    }
                    if (r1 == match_result::excluded) {
                        saw_excluded = true;
                    }
                    const auto r2 = n.qlazy ? try_more() : try_stop();
                    if (r2 == match_result::matched || r2 == match_result::exhausted) {
                        return r2;
                    }
                    if (r2 == match_result::excluded) {
                        saw_excluded = true;
                    }
                    const auto res = saw_excluded ? match_result::excluded : match_result::nomatch;
                    if (memoize && rep >= n.qmin) {
                        visited_unbounded[cur_pos] = (res == match_result::excluded) ? 2 : 1;
                    }
                    return res;
                };
                return step(step, 0, pos, caps);
            }
        }
        return match_result::nomatch;
    }

    llama_grammar_trigger_match search(
            const std::string      & input,
            const std::set<size_t> & rejected_starts,
            bool                     is_full_anchored,
            size_t                   max_steps = MAX_EVAL_STEPS) const {
        if (!valid) {
            return {};
        }

        auto run_at = [&](size_t start_pos, bool require_full_end, llama_grammar_trigger_match & out_match) -> match_result {
            if (n_captures == 0 && rejected_starts.count(start_pos) != 0) {
                return match_result::excluded;
            }
            cap_vec caps(n_captures + 1);
            size_t steps = 0;
            eval_ctx ctx = { input, &rejected_starts, steps, max_steps };

            const auto accept = [&](size_t end_pos, cap_vec & final_caps) -> match_result {
                if (require_full_end && end_pos != input.size()) {
                    return match_result::nomatch;
                }
                size_t replay_start  = start_pos;
                size_t winning_group = 0;
                for (size_t g = 1; g <= n_captures; ++g) {
                    if (final_caps[g].matched && final_caps[g].end > final_caps[g].start) {
                        replay_start  = final_caps[g].start;
                        winning_group = g;
                        break;
                    }
                }
                if (rejected_starts.count(replay_start) != 0) {
                    return match_result::excluded;
                }
                out_match = { replay_start, end_pos, start_pos, winning_group, /* exhausted = */ false };
                return match_result::matched;
            };

            return eval(root, start_pos, caps, accept, ctx);
        };

        llama_grammar_trigger_match result;
        const bool bol_only = always_starts_at_bol(root);
        const bool eol_only = always_ends_at_eol(root);

        if (is_full_anchored) {
            const auto r = run_at(0, /* require_full_end = */ true, result);
            if (r == match_result::matched) {
                return result;
            }
            if (r == match_result::exhausted) {
                result.exhausted = true;
                return result;
            }
            if (bol_only && eol_only) {
                return {};
            }
        }
        const size_t max_start = bol_only ? 0 : input.size();
        for (size_t start_pos = 0; start_pos <= max_start; ++start_pos) {
            const auto r = run_at(start_pos, /* require_full_end = */ false, result);
            if (r == match_result::matched) {
                return result;
            }
            if (r == match_result::exhausted) {
                result.exhausted = true;
                return result;
            }
        }
        return {};
    }
};

static llama_grammar_trigger_match llama_grammar_find_match_with_ast(
        const llama_grammar_trigger_pattern & trigger_pattern,
        const std::string                   & input,
        const std::set<size_t>              & rejected_starts,
        bool                                  is_full_anchored,
        bool                                * ast_ok = nullptr) {
    if (!trigger_pattern.ast_parsed) {
        auto parsed = std::make_shared<llama_grammar_regex_ast>();
        if (parsed->parse(trigger_pattern.pattern)) {
            trigger_pattern.ast = std::move(parsed);
        }
        trigger_pattern.ast_parsed = true;
    }
    if (ast_ok != nullptr) {
        *ast_ok = (trigger_pattern.ast != nullptr);
    }
    if (!trigger_pattern.ast) {
        return {};
    }
    return trigger_pattern.ast->search(input, rejected_starts, is_full_anchored);
}

size_t llama_grammar_trigger_pattern::find(const std::string & input) const {
    return find_match(input).start;
}

llama_grammar_trigger_match llama_grammar_trigger_pattern::find_match(const std::string & input) const {
    const bool is_full_anchored = !pattern.empty() && pattern.front() == '^' && pattern.back() == '$';
    return llama_grammar_regex_find_match_from(input, regex, is_full_anchored, 0);
}


//
// implementation
//

uint32_t llama_grammar_parser::get_symbol_id(const char * src, size_t len) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    auto result = symbol_ids.emplace(std::string(src, len), next_id);
    return result.first->second;
}

uint32_t llama_grammar_parser::generate_symbol_id(const std::string & base_name) {
    uint32_t next_id = static_cast<uint32_t>(symbol_ids.size());
    symbol_ids[base_name + '_' + std::to_string(next_id)] = next_id;
    return next_id;
}

void llama_grammar_parser::add_rule(uint32_t rule_id, const llama_grammar_rule & rule) {
    if (rules.size() <= rule_id) {
        rules.resize(rule_id + 1);
    }
    rules[rule_id] = rule;
}

const char * llama_grammar_parser::parse_alternates(
        const char        * src,
        const std::string & rule_name,
        uint32_t            rule_id,
        bool                is_nested) {
    llama_grammar_rule rule;
    const char * pos = parse_sequence(src, rule_name, rule, is_nested);
    while (*pos == '|') {
        rule.push_back({LLAMA_GRETYPE_ALT, 0});
        pos = parse_space(pos + 1, true);
        pos = parse_sequence(pos, rule_name, rule, is_nested);
    }
    rule.push_back({LLAMA_GRETYPE_END, 0});
    add_rule(rule_id, rule);
    return pos;
}

const char * llama_grammar_parser::parse_sequence(
        const char         * src,
        const std::string  & rule_name,
        llama_grammar_rule & rule,
        bool               is_nested) {
    size_t last_sym_start = rule.size();
    const char * pos = src;
    uint64_t n_prev_rules = 1;

    // use UINT64_MAX as the empty value because we aligned to the proper uint64_t type so -1 can't be used
    // (though it's technically the same as -1 now)
    auto handle_repetitions = [&](uint64_t min_times, uint64_t max_times) {
        bool no_max = max_times == UINT64_MAX;
        if (last_sym_start == rule.size()) {
            throw std::runtime_error(std::string("expecting preceding item to */+/?/{ at ") + pos);
        }

        // apply transformation to previous symbol (last_sym_start to end) according to
        // the following rewrite rules:
        // S{m,n} --> S S S (m times) S'(n-m)
        //            S'(x)   ::= S S'(x-1) |
        //            (... n-m definitions of these S' rules ...)
        //            S'(1)   ::= S |
        // S{m,} -->  S S S (m times) S'
        //            S'     ::= S S' |
        // S*     --> S{0,}
        //        --> S'     ::= S S' |
        // S+     --> S{1,}
        //        --> S S'
        //            S'     ::= S S' |
        // S?     --> S{0,1}
        //        --> S'
        //            S'     ::= S |

        llama_grammar_rule prev_rule(rule.begin() + last_sym_start, rule.end());
        // Calculate the total number of rules that will be generated by this repetition
        uint64_t total_rules = 1; // Start with 1 for the original rule
        if (!no_max && max_times > 0) {
            total_rules = max_times;
        } else if (min_times > 0) {
            total_rules = min_times;
        }

        if (n_prev_rules * total_rules >= MAX_REPETITION_THRESHOLD) {
            throw std::runtime_error("number of rules that are going to be repeated multiplied by the new repetition exceeds sane defaults, please reduce the number of repetitions or rule complexity");
        }

        if (min_times == 0) {
            rule.resize(last_sym_start);
        } else {
            // Repeat the previous elements (min_times - 1) times
            for (uint64_t i = 1; i < min_times; i++) {
                rule.insert(rule.end(), prev_rule.begin(), prev_rule.end());
            }
        }

        uint32_t last_rec_rule_id = 0;
        auto n_opt = no_max ? 1 : max_times - min_times;

        llama_grammar_rule rec_rule(prev_rule);
        for (uint64_t i = 0; i < n_opt; i++) {
            rec_rule.resize(prev_rule.size());
            uint32_t rec_rule_id = generate_symbol_id( rule_name);
            if (i > 0 || no_max) {
                rec_rule.push_back({LLAMA_GRETYPE_RULE_REF, no_max ? rec_rule_id : last_rec_rule_id});
            }
            rec_rule.push_back({LLAMA_GRETYPE_ALT, 0});
            rec_rule.push_back({LLAMA_GRETYPE_END, 0});
            add_rule( rec_rule_id, rec_rule);
            last_rec_rule_id = rec_rule_id;
        }
        if (n_opt > 0) {
            rule.push_back({LLAMA_GRETYPE_RULE_REF, last_rec_rule_id});
        }
        n_prev_rules *= total_rules;
        GGML_ASSERT(n_prev_rules >= 1);
    };

    while (*pos) {
        if (*pos == '"') { // literal string
            pos++;
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != '"') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                     pos       = char_pair.second;
                rule.push_back({LLAMA_GRETYPE_CHAR, char_pair.first});
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '[') { // char range(s)
            pos++;
            enum llama_gretype start_type = LLAMA_GRETYPE_CHAR;
            if (*pos == '^') {
                pos++;
                start_type = LLAMA_GRETYPE_CHAR_NOT;
            }
            last_sym_start = rule.size();
            n_prev_rules = 1;
            while (*pos != ']') {
                if (!*pos) {
                    throw std::runtime_error("unexpected end of input");
                }
                auto char_pair = parse_char(pos);
                     pos       = char_pair.second;
                enum llama_gretype type = last_sym_start < rule.size()
                    ? LLAMA_GRETYPE_CHAR_ALT
                    : start_type;

                rule.push_back({type, char_pair.first});
                if (pos[0] == '-' && pos[1] != ']') {
                    if (!pos[1]) {
                        throw std::runtime_error("unexpected end of input");
                    }
                    auto endchar_pair = parse_char(pos + 1);
                         pos          = endchar_pair.second;
                    rule.push_back({LLAMA_GRETYPE_CHAR_RNG_UPPER, endchar_pair.first});
                }
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '<' || *pos == '!') { // token
            auto type = LLAMA_GRETYPE_TOKEN;
            if (*pos == '!') { // token inverse
                type = LLAMA_GRETYPE_TOKEN_NOT;
                pos++;
            }
            auto token_pair = parse_token(vocab, pos);
            const char * token_end  = token_pair.second;
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({type, token_pair.first});
            pos = parse_space(token_end, is_nested);
        } else if (is_word_char(*pos)) { // rule reference
            const char * name_end    = parse_name(pos);
            uint32_t ref_rule_id = get_symbol_id(pos, name_end - pos);
            pos = parse_space(name_end, is_nested);
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({LLAMA_GRETYPE_RULE_REF, ref_rule_id});
        } else if (*pos == '(') { // grouping
            // parse nested alternates into synthesized rule
            pos = parse_space(pos + 1, true);
            uint32_t n_rules_before = symbol_ids.size();
            uint32_t sub_rule_id = generate_symbol_id(rule_name);
            pos = parse_alternates(pos, rule_name, sub_rule_id, true);
            n_prev_rules = std::max(1u, (uint32_t)symbol_ids.size() - n_rules_before);
            last_sym_start = rule.size();
            // output reference to synthesized rule
            rule.push_back({LLAMA_GRETYPE_RULE_REF, sub_rule_id});
            if (*pos != ')') {
                throw std::runtime_error(std::string("expecting ')' at ") + pos);
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '.') { // any char
            last_sym_start = rule.size();
            n_prev_rules = 1;
            rule.push_back({LLAMA_GRETYPE_CHAR_ANY, 0});
            pos = parse_space(pos + 1, is_nested);
        } else if (*pos == '*') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, -1);
        } else if (*pos == '+') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(1, -1);
        } else if (*pos == '?') {
            pos = parse_space(pos + 1, is_nested);
            handle_repetitions(0, 1);
        } else if (*pos == '{') {
            pos = parse_space(pos + 1, is_nested);

            if (!is_digit_char(*pos)) {
                throw std::runtime_error(std::string("expecting an int at ") + pos);
            }
            const char * int_end = parse_int(pos);
            uint64_t min_times = std::stoull(std::string(pos, int_end - pos));
            pos = parse_space(int_end, is_nested);

            uint64_t max_times = UINT64_MAX; // default: no max limit

            if (*pos == '}') {
                max_times = min_times;
                pos = parse_space(pos + 1, is_nested);
            } else if (*pos == ',') {
                pos = parse_space(pos + 1, is_nested);

                if (is_digit_char(*pos)) {
                    const char * int_end = parse_int(pos);
                    max_times = std::stoull(std::string(pos, int_end - pos));
                    pos = parse_space(int_end, is_nested);
                }

                if (*pos != '}') {
                    throw std::runtime_error(std::string("expecting '}' at ") + pos);
                }
                pos = parse_space(pos + 1, is_nested);
            } else {
                throw std::runtime_error(std::string("expecting ',' at ") + pos);
            }
            bool has_max = max_times != UINT64_MAX;
            if (min_times > MAX_REPETITION_THRESHOLD || (has_max && max_times > MAX_REPETITION_THRESHOLD)) {
                throw std::runtime_error(std::string("number of repetitions exceeds sane defaults, please reduce the number of repetitions"));
            }
            handle_repetitions(min_times, max_times);
        } else {
            break;
        }
    }
    return pos;
}

const char * llama_grammar_parser::parse_rule(const char * src) {
    const char * name_end = parse_name(src);
    const char * pos      = parse_space(name_end, false);
    size_t       name_len = name_end - src;
    uint32_t     rule_id  = get_symbol_id(src, name_len);
    const std::string name(src, name_len);

    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) {
        throw std::runtime_error(std::string("expecting ::= at ") + pos);
    }
    pos = parse_space(pos + 3, true);

    pos = parse_alternates(pos, name, rule_id, false);

    if (*pos == '\r') {
        pos += pos[1] == '\n' ? 2 : 1;
    } else if (*pos == '\n') {
        pos++;
    } else if (*pos) {
        throw std::runtime_error(std::string("expecting newline or end at ") + pos);
    }
    return parse_space(pos, true);
}

bool llama_grammar_parser::parse(const char * src) {
    try {
        const char * pos = parse_space(src, true);
        while (*pos) {
            pos = parse_rule(pos);
        }
        // Validate the state to ensure that all rules are defined
        for (const auto & rule : rules) {
            if (rule.empty()) {
                throw std::runtime_error("Undefined rule");
            }
            for (const auto & elem : rule) {
                if (elem.type == LLAMA_GRETYPE_RULE_REF) {
                    // Ensure that the rule at that location exists
                    if (elem.value >= rules.size() || rules[elem.value].empty()) {
                        // Get the name of the rule that is missing
                        for (const auto & kv : symbol_ids) {
                            if (kv.second == elem.value) {
                                throw std::runtime_error("Undefined rule identifier '" + kv.first + "'");
                            }
                        }
                    }
                }
            }
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "%s: error parsing grammar: %s\n\n%s\n", __func__, err.what(), src);
        rules.clear();
        return false;
    }

    return true;
}

void llama_grammar_parser::print(FILE * file) {
    try {
        std::map<uint32_t, std::string> symbol_id_names;
        for (const auto & kv : symbol_ids) {
            symbol_id_names[kv.second] = kv.first;
        }
        for (size_t i = 0, end = rules.size(); i < end; i++) {
            // fprintf(file, "%zu: ", i);
            // print_rule_binary(file, rules[i]);
            print_rule(file, uint32_t(i), rules[i], symbol_id_names);
            // fprintf(file, "\n");
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "\n%s: error printing grammar: %s\n", __func__, err.what());
    }
}

llama_grammar_stack llama_grammar_parser::c_rules() const {
    llama_grammar_stack ret;
    ret.reserve(rules.size());
    for (const auto & rule : rules) {
        ret.push_back(rule.data());
    }
    return ret;
}

// returns true iff pos points to the end of one of the definitions of a rule
static bool llama_grammar_is_end_of_sequence(const llama_grammar_element * pos) {
    switch (pos->type) {
        case LLAMA_GRETYPE_END: return true;  // NOLINT
        case LLAMA_GRETYPE_ALT: return true;  // NOLINT
        default:                return false;
    }
}

// returns true iff chr satisfies the char range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static std::pair<bool, const llama_grammar_element *> llama_grammar_match_char(
        const llama_grammar_element * pos,
        const uint32_t                chr) {
    bool found            = false;
    bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;

    GGML_ASSERT(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT); // NOLINT

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            // inclusive range, e.g. [a-z]
            found = found || (pos->value <= chr && chr <= pos[1].value);
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            // Any character matches "."
            found = true;
            pos += 1;
        } else {
            // exact char match, e.g. [a] or "a"
            found = found || pos->value == chr;
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    return std::make_pair(found == is_positive_char, pos);
}

// returns true iff some continuation of the given partial UTF-8 sequence could satisfy the char
// range at pos (regular or inverse range)
// asserts that pos is pointing to a char range element
static bool llama_grammar_match_partial_char(
        const llama_grammar_element * pos,
        const llama_partial_utf8      partial_utf8) {
    bool is_positive_char = pos->type == LLAMA_GRETYPE_CHAR || pos->type == LLAMA_GRETYPE_CHAR_ANY;
    GGML_ASSERT(is_positive_char || pos->type == LLAMA_GRETYPE_CHAR_NOT);

    uint32_t partial_value = partial_utf8.value;
    int      n_remain      = partial_utf8.n_remain;

    // invalid sequence or 7-bit char split across 2 bytes (overlong)
    if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) {
        return false;
    }

    // range of possible code points this partial UTF-8 sequence could complete to
    uint32_t low  = partial_value << (n_remain * 6);
    uint32_t high = low | ((1 << (n_remain * 6)) - 1);

    if (low == 0) {
        if (n_remain == 2) {
            low = 1 << 11;
        } else if (n_remain == 3) {
            low = 1 << 16;
        }
    }

    do {
        if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
            // inclusive range, e.g. [a-z]
            if (pos->value <= high && low <= pos[1].value) {
                return is_positive_char;
            }
            pos += 2;
        } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
            // Any character matches "."
            return true;
        } else {
            // exact char match, e.g. [a] or "a"
            if (low <= pos->value && pos->value <= high) {
                return is_positive_char;
            }
            pos += 1;
        }
    } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

    return !is_positive_char;
}

// returns true iff token matches the rule at pos (regular or inverse)
// asserts that pos is pointing to a token element
static bool llama_grammar_match_token(
    const llama_grammar_element * pos,
    const llama_token             token) {
    GGML_ASSERT(pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT);
    if (pos->type == LLAMA_GRETYPE_TOKEN) {
        return pos->value == static_cast<uint32_t>(token);
    }
    if (pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        return pos->value != static_cast<uint32_t>(token);
    }
    return false;
}

// transforms a grammar pushdown stack into N possible stacks, all ending
// at a character range (terminal element)
static void llama_grammar_advance_stack(
        const llama_grammar_rules  & rules,
        const llama_grammar_stack  & stack,
        llama_grammar_stacks & new_stacks) {
    std::vector<llama_grammar_stack> todo;
    todo.push_back(stack);

    auto stack_cmp = [](const llama_grammar_stack & a, const llama_grammar_stack & b) {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
            [](const llama_grammar_element * pa, const llama_grammar_element * pb) {
                return pa < pb;  // Compare pointer addresses
            }
        );
    };

    std::set<llama_grammar_stack, decltype(stack_cmp)> seen(stack_cmp);

    while (!todo.empty()) {
        llama_grammar_stack curr_stack = std::move(todo.back());
        todo.pop_back();

        if (seen.find( curr_stack) != seen.end()) {
            continue;
        }
        seen.insert(curr_stack);

        if (curr_stack.empty()) {
            if (std::find(new_stacks.begin(), new_stacks.end(), curr_stack) == new_stacks.end()) {
                new_stacks.emplace_back(std::move(curr_stack));
            }
            continue;
        }

        const llama_grammar_element * pos = curr_stack.back();

        switch (pos->type) {
        case LLAMA_GRETYPE_RULE_REF: {
            const size_t                  rule_id = static_cast<size_t>(pos->value);
            const llama_grammar_element * subpos  = rules[rule_id].data();
            do {
                // init new stack without the top (pos)
                llama_grammar_stack next_stack(curr_stack.begin(), curr_stack.end() - 1);
                if (!llama_grammar_is_end_of_sequence(pos + 1)) {
                    // if this rule ref is followed by another element, add that to stack
                    next_stack.push_back(pos + 1);
                }
                if (!llama_grammar_is_end_of_sequence(subpos)) {
                    // if alternate is nonempty, add to stack
                    next_stack.push_back(subpos);
                }
                todo.push_back(std::move(next_stack));
                while (!llama_grammar_is_end_of_sequence(subpos)) {
                    // scan to end of alternate def
                    subpos++;
                }
                if (subpos->type == LLAMA_GRETYPE_ALT) {
                    // there's another alternate def of this rule to process
                    subpos++;
                } else {
                    break;
                }
            } while (true);
            break;
        }
        case LLAMA_GRETYPE_CHAR:
        case LLAMA_GRETYPE_CHAR_NOT:
        case LLAMA_GRETYPE_CHAR_ANY:
        case LLAMA_GRETYPE_TOKEN:
        case LLAMA_GRETYPE_TOKEN_NOT:
            if (std::find(new_stacks.begin(), new_stacks.end(), curr_stack) == new_stacks.end()) {
                // only add the stack if it's not a duplicate of one we already have
                new_stacks.emplace_back(std::move(curr_stack));
            }
            break;
        default:
            // end of alternate (LLAMA_GRETYPE_END, LLAMA_GRETYPE_ALT) or middle of char range
            // (LLAMA_GRETYPE_CHAR_ALT, LLAMA_GRETYPE_CHAR_RNG_UPPER); stack should never be left on
            // those
            GGML_ABORT("fatal error");
        }
    }
}

static llama_grammar_candidates llama_grammar_reject_candidates(
        const llama_grammar_rules      & rules,
        const llama_grammar_stacks     & stacks,
        const llama_grammar_candidates & candidates) {
    GGML_ASSERT(!stacks.empty()); // REVIEW

    if (candidates.empty()) {
        return {};
    }

    auto rejects = llama_grammar_reject_candidates_for_stack(rules, stacks.front(), candidates);

    for (size_t i = 1, size = stacks.size(); i < size; ++i) {
        rejects = llama_grammar_reject_candidates_for_stack(rules, stacks[i], rejects);
    }

    return rejects;
}

static bool llama_grammar_detect_left_recursion(
        const llama_grammar_rules & rules,
        size_t rule_index,
        std::vector<bool> * rules_visited,
        std::vector<bool> * rules_in_progress,
        std::vector<bool> * rules_may_be_empty) {
    if ((*rules_in_progress)[rule_index]) {
        return true;
    }

    (*rules_in_progress)[rule_index] = true;

    const llama_grammar_rule & rule = rules[rule_index];

    // First check if the rule might produce the empty string. This could be done combined with the second
    // step but it's more readable as two steps.
    bool at_rule_start = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (llama_grammar_is_end_of_sequence(&rule[i])) {
            if (at_rule_start) {
                (*rules_may_be_empty)[rule_index] = true;
                break;
            }
            at_rule_start = true;
        } else {
            at_rule_start = false;
        }
    }

    // Second, recurse into leftmost nonterminals (or next-leftmost as long as the previous nonterminal may
    // be empty)
    bool recurse_into_nonterminal = true;
    for (size_t i = 0; i < rule.size(); i++) {
        if (rule[i].type == LLAMA_GRETYPE_RULE_REF && recurse_into_nonterminal) {
            if (llama_grammar_detect_left_recursion(rules, (size_t)rule[i].value, rules_visited, rules_in_progress, rules_may_be_empty)) {
                return true;
            }
            if (!((*rules_may_be_empty)[(size_t)rule[i].value])) {
                recurse_into_nonterminal = false;
            }
        } else if (llama_grammar_is_end_of_sequence(&rule[i])) {
            recurse_into_nonterminal = true;
        } else {
            recurse_into_nonterminal = false;
        }
    }

    (*rules_in_progress)[rule_index] = false;
    (*rules_visited)[rule_index] = true;

    return false;
}

const llama_grammar_rules & llama_grammar_get_rules(const struct llama_grammar * grammar) {
    return grammar->rules;
}

llama_grammar_stacks & llama_grammar_get_stacks(struct llama_grammar * grammar) {
    return grammar->stacks;
}

static void llama_grammar_accept_chr(
        const struct llama_grammar & grammar,
        const llama_grammar_stack  & stack,
              uint32_t               chr,
              llama_grammar_stacks & new_stacks) {
    if (stack.empty()) {
        return;
    }

    const llama_grammar_element * pos = stack.back();

    // ignore if this turns into a token
    if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        return;
    }

    auto match = llama_grammar_match_char(pos, chr);
    if (match.first) {
        llama_grammar_stack new_stack(stack.begin(), stack.end() - 1);
        if (!llama_grammar_is_end_of_sequence(match.second)) {
            new_stack.push_back(match.second);
        }
        llama_grammar_advance_stack(grammar.rules, new_stack, new_stacks);
    }
}

void llama_grammar_accept(struct llama_grammar * grammar, uint32_t chr) {
    llama_grammar_stacks stacks_new;
    stacks_new.reserve(grammar->stacks.size());

    for (const auto & stack : grammar->stacks) {
        llama_grammar_accept_chr(*grammar, stack, chr, stacks_new);
    }

    grammar->stacks = std::move(stacks_new);
}

llama_grammar_candidates llama_grammar_reject_candidates_for_stack(
        const llama_grammar_rules      & rules,
        const llama_grammar_stack      & stack,
        const llama_grammar_candidates & candidates) {

    llama_grammar_candidates rejects;
    rejects.reserve(candidates.size());

    if (stack.empty()) {
        for (const auto & tok : candidates) {
            if (*tok.code_points != 0 || tok.partial_utf8.n_remain != 0) {
                rejects.push_back(tok);
            }
        }
        return rejects;
    }

    const llama_grammar_element * stack_pos = stack.back();

    // if the top of the stack is a token rule, then we only need to check the token id
    if (stack_pos->type == LLAMA_GRETYPE_TOKEN || stack_pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
        for (const auto & tok : candidates) {
            if (*tok.code_points == 0) {
                // reached the end of a token consumed by char rules, reject iff it ended
                // in a partial response
                if (tok.partial_utf8.n_remain != 0) {
                    rejects.push_back(tok);
                }
            } else if (!llama_grammar_match_token(stack_pos, tok.id)) {
                rejects.push_back(tok);
            }
        }
        return rejects;
    }

    llama_grammar_candidates next_candidates;
    next_candidates.reserve(candidates.size());

    for (const auto & tok : candidates) {
        if (*tok.code_points == 0) {
            // reached end of full codepoints in token, reject iff it ended in a partial sequence
            // that cannot satisfy this position in grammar
            if (tok.partial_utf8.n_remain != 0 &&
                    !llama_grammar_match_partial_char(stack_pos, tok.partial_utf8)) {
                rejects.push_back(tok);
            }
        } else if (llama_grammar_match_char(stack_pos, *tok.code_points).first) {
            next_candidates.push_back({ tok.index, tok.code_points + 1, tok.partial_utf8, tok.id });
        } else {
            rejects.push_back(tok);
        }
    }

    const auto * stack_pos_after = llama_grammar_match_char(stack_pos, 0).second;

    // update top of stack to next element, if any
    llama_grammar_stack stack_after(stack.begin(), stack.end() - 1);
    if (!llama_grammar_is_end_of_sequence(stack_pos_after)) {
        stack_after.push_back(stack_pos_after);
    }
    llama_grammar_stacks next_stacks;
    llama_grammar_advance_stack(rules, stack_after, next_stacks);

    auto next_rejects = llama_grammar_reject_candidates(rules, next_stacks, next_candidates);
    for (const auto & tok : next_rejects) {
        rejects.push_back({ tok.index, tok.code_points - 1, tok.partial_utf8, tok.id });
    }

    return rejects;
}

////////////////////

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
        const llama_grammar_element ** rules,
        size_t n_rules,
        size_t start_rule_index) {
    const llama_grammar_element * pos;

    // copy rule definitions into vectors
    llama_grammar_rules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        for (pos = rules[i]; pos->type != LLAMA_GRETYPE_END; pos++) {
            vec_rules[i].push_back(*pos);
        }
        vec_rules[i].push_back({LLAMA_GRETYPE_END, 0});
    }

    // Check for left recursion
    std::vector<bool> rules_visited(n_rules);
    std::vector<bool> rules_in_progress(n_rules);
    std::vector<bool> rules_may_be_empty(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        if (rules_visited[i]) {
            continue;
        }
        if (llama_grammar_detect_left_recursion(vec_rules, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
            LLAMA_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu", i);
            return nullptr;
        }
    }

    // loop over alternates of start rule to build initial stacks
    llama_grammar_stacks stacks;
    pos = vec_rules[start_rule_index].data();
    do {
        llama_grammar_stack stack;
        if (!llama_grammar_is_end_of_sequence(pos)) {
            // if alternate is nonempty, add to stack
            stack.push_back(pos);
        }
        llama_grammar_advance_stack(vec_rules, stack, stacks);
        while (!llama_grammar_is_end_of_sequence(pos)) {
            // scan to end of alternate def
            pos++;
        }
        if (pos->type == LLAMA_GRETYPE_ALT) {
            // there's another alternate def of this rule to process
            pos++;
        } else {
            break;
        }
    } while (true);

    // Important: vec_rules has to be moved here, not copied, because stacks contains
    // pointers to elements of vec_rules. If vec_rules were copied into llama_grammar
    // then the pointers would be invalidated when the local vec_rules goes out of scope.
    return new llama_grammar {
        vocab,
        std::move(vec_rules),
        std::move(stacks),
        /* .partial_utf8 = */             {},
        /* .lazy = */                     false,
        /* .awaiting_trigger = */         false,
        /* .trigger_buffer = */           "",
        /* .trigger_buffer_positions = */ {},
        /* .trigger_tokens = */           {},
        /* .trigger_patterns = */         {},
        /* .trigger_rejected_starts = */  {},
    };
}

struct llama_grammar * llama_grammar_init_impl(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                              bool lazy,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens) {
    llama_grammar_parser parser(vocab);

    // if there is a grammar, parse it
    // rules will be empty (default) if there are parse errors
    if (!parser.parse(grammar_str) || parser.rules.empty()) {
        LLAMA_LOG_ERROR("failed to parse grammar\n");
        return nullptr;
    }

    // Ensure that the grammar contains the start symbol
    if (parser.symbol_ids.find(grammar_root) == parser.symbol_ids.end()) {
        LLAMA_LOG_ERROR("grammar does not contain a '%s' symbol\n", grammar_root);
        return nullptr;
    }

    std::vector<const llama_grammar_element *> grammar_rules(parser.c_rules());

    const size_t n_rules = grammar_rules.size();
    const size_t start_rule_index = parser.symbol_ids.at(grammar_root);

    const llama_grammar_element * pos;

    // copy rule definitions into vectors
    llama_grammar_rules vec_rules(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        for (pos = grammar_rules[i]; pos->type != LLAMA_GRETYPE_END; pos++) {
            vec_rules[i].push_back(*pos);
        }
        vec_rules[i].push_back({LLAMA_GRETYPE_END, 0});
    }

    // Check for left recursion
    std::vector<bool> rules_visited(n_rules);
    std::vector<bool> rules_in_progress(n_rules);
    std::vector<bool> rules_may_be_empty(n_rules);
    for (size_t i = 0; i < n_rules; i++) {
        if (rules_visited[i]) {
            continue;
        }
        if (llama_grammar_detect_left_recursion(vec_rules, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
            LLAMA_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu\n", i);
            return nullptr;
        }
    }

    // loop over alternates of start rule to build initial stacks
    llama_grammar_stacks stacks;
    pos = vec_rules[start_rule_index].data();
    do {
        llama_grammar_stack stack;
        if (!llama_grammar_is_end_of_sequence(pos)) {
            // if alternate is nonempty, add to stack
            stack.push_back(pos);
        }
        llama_grammar_advance_stack(vec_rules, stack, stacks);
        while (!llama_grammar_is_end_of_sequence(pos)) {
            // scan to end of alternate def
            pos++;
        }
        if (pos->type == LLAMA_GRETYPE_ALT) {
            // there's another alternate def of this rule to process
            pos++;
        } else {
            break;
        }
    } while (true);

    std::vector<llama_token>    vec_trigger_tokens;
    std::vector<llama_grammar_trigger_pattern> vec_trigger_patterns;
    for (size_t i = 0; i < num_trigger_tokens; i++) {
        GGML_ASSERT(trigger_tokens != nullptr);
        vec_trigger_tokens.push_back(trigger_tokens[i]);
    }
    for (size_t i = 0; i < num_trigger_patterns; i++) {
        GGML_ASSERT(trigger_patterns != nullptr);
        auto & trigger = vec_trigger_patterns.emplace_back();
        trigger.pattern = trigger_patterns[i];
        trigger.regex = std::regex(trigger.pattern);
    }

    const size_t n_trigger_patterns = vec_trigger_patterns.size();

    // Important: vec_rules has to be moved here, not copied, because stacks contains
    // pointers to elements of vec_rules. If vec_rules were copied into llama_grammar
    // then the pointers would be invalidated when the local vec_rules goes out of scope.
    return new llama_grammar {
        vocab,
        std::move(vec_rules),
        std::move(stacks),
        /* .partial_utf8 = */             {},
        /* .lazy = */                     lazy,
        /* .awaiting_trigger = */         lazy,
        /* .trigger_buffer = */           "",
        /* .trigger_buffer_positions = */ {},
        std::move(vec_trigger_tokens),
        std::move(vec_trigger_patterns),
        std::vector<std::set<size_t>>(n_trigger_patterns),
    };
}

void llama_grammar_free_impl(struct llama_grammar * grammar) {
    if (grammar == nullptr) {
        return;
    }

    delete grammar;
}

struct llama_grammar * llama_grammar_clone_impl(const struct llama_grammar & grammar) {
    auto * result = new llama_grammar {
        grammar.vocab,
        grammar.rules,
        grammar.stacks,
        grammar.partial_utf8,
        grammar.lazy,
        grammar.awaiting_trigger,
        grammar.trigger_buffer,
        grammar.trigger_buffer_positions,
        grammar.trigger_tokens,
        grammar.trigger_patterns,
        grammar.trigger_rejected_starts,
    };

    // redirect elements in stacks to point to new rules
    for (size_t is = 0; is < result->stacks.size(); is++) {
        for (size_t ie = 0; ie < result->stacks[is].size(); ie++) {
            for (size_t ir0 = 0; ir0 < grammar.rules.size(); ir0++) {
                for (size_t ir1 = 0; ir1 < grammar.rules[ir0].size(); ir1++) {
                    if (grammar.stacks[is][ie] == &grammar.rules[ir0][ir1]) {
                        result->stacks[is][ie] =  &result->rules[ir0][ir1];
                    }
                }
            }
        }
    }

    return result;
}

void llama_grammar_apply_impl(const struct llama_grammar & grammar, llama_token_data_array * cur_p) {
    GGML_ASSERT(grammar.vocab != nullptr);

    if (grammar.awaiting_trigger) {
        return;
    }

    bool allow_eog = false;
    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            allow_eog = true;
            break;
        }
    }

    std::vector<std::pair<std::vector<uint32_t>, llama_partial_utf8>> candidates_decoded;
    candidates_decoded.reserve(cur_p->size);

    llama_grammar_candidates candidates_grammar;
    candidates_grammar.reserve(cur_p->size);

    for (size_t i = 0; i < cur_p->size; ++i) {
        const llama_token id      = cur_p->data[i].id;
        const std::string & piece = grammar.vocab->token_to_piece(id);

        if (grammar.vocab->is_eog(id)) {
            if (!allow_eog) {
                cur_p->data[i].logit = -INFINITY;
            }
        } else if (piece.empty() || piece[0] == 0) {
            cur_p->data[i].logit = -INFINITY;
        } else {
            candidates_decoded.push_back(decode_utf8(piece, grammar.partial_utf8));
            candidates_grammar.push_back({ i, candidates_decoded.back().first.data(), candidates_decoded.back().second, id });
        }
    }

    const auto rejects = llama_grammar_reject_candidates(grammar.rules, grammar.stacks, candidates_grammar);
    for (const auto & reject : rejects) {
        cur_p->data[reject.index].logit = -INFINITY;
    }
}

static size_t llama_grammar_find_control_provenance_mismatch(
        const struct llama_grammar & grammar,
        const llama_grammar_stacks & stacks_before_token,
        const llama_partial_utf8   & partial_utf8_before_token,
        llama_token                  token,
        const std::string          & piece,
        size_t                       piece_start,
        size_t                       match_end) {
    if (grammar.vocab == nullptr) {
        return std::string::npos;
    }

    auto check_control_token_elem = [&](const llama_grammar_element * pos, size_t fail_byte, bool require_different_token) -> bool {
        if (pos->type != LLAMA_GRETYPE_TOKEN) {
            return false;
        }
        if (require_different_token && llama_grammar_match_token(pos, token)) {
            return false;
        }
        const llama_token expected_id = (llama_token) pos->value;
        if (expected_id < 0 || expected_id >= (llama_token) grammar.vocab->n_tokens()) {
            return false;
        }
        if (!grammar.vocab->is_control(expected_id)) {
            return false;
        }
        const std::string & expected_piece = grammar.vocab->token_to_piece(expected_id);
        return !expected_piece.empty() &&
               fail_byte + expected_piece.size() <= match_end &&
               grammar.trigger_buffer.compare(fail_byte, expected_piece.size(), expected_piece) == 0;
    };

    // 1. Direct control-token requirement at the start of this token.
    for (const auto & stack : stacks_before_token) {
        if (!stack.empty() && check_control_token_elem(stack.back(), piece_start, /* require_different_token = */ true)) {
            return piece_start;
        }
    }

    // 2. Mid-token boundary where a text token spans a literal prefix into a control marker
    // (e.g. a single token containing a leading space and the start of a control marker).
    const auto decoded = decode_utf8_with_offsets(piece, partial_utf8_before_token);
    if (decoded.empty()) {
        return std::string::npos;
    }

    for (const auto & stack : stacks_before_token) {
        if (stack.empty()) {
            continue;
        }
        const llama_grammar_element * pos = stack.back();
        if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
            continue;
        }

        llama_grammar_stacks current_stacks = { stack };
        for (const auto & [cp, byte_off] : decoded) {
            const size_t fail_byte = piece_start + byte_off;
            for (const auto & cur_stack : current_stacks) {
                if (!cur_stack.empty() && check_control_token_elem(cur_stack.back(), fail_byte, /* require_different_token = */ false)) {
                    return fail_byte;
                }
            }

            llama_grammar_stacks next_stacks;
            for (const auto & cur_stack : current_stacks) {
                llama_grammar_accept_chr(grammar, cur_stack, cp, next_stacks);
            }
            current_stacks = std::move(next_stacks);
            if (current_stacks.empty()) {
                break;
            }
        }
    }

    return std::string::npos;
}

void llama_grammar_accept_impl(struct llama_grammar & grammar, llama_token token) {
    GGML_ASSERT(grammar.vocab != nullptr);

    const auto & piece = grammar.vocab->token_to_piece(token);

    if (grammar.awaiting_trigger) {
        auto clear_trigger_state = [&grammar]() {
            grammar.trigger_buffer.clear();
            grammar.trigger_buffer_positions.clear();
            for (auto & rejected : grammar.trigger_rejected_starts) {
                rejected.clear();
            }
        };

        if (std::find(grammar.trigger_tokens.begin(), grammar.trigger_tokens.end(), token) != grammar.trigger_tokens.end()) {
            grammar.awaiting_trigger = false;
            clear_trigger_state();
            llama_grammar_accept_token(grammar, token, piece);
            LLAMA_LOG_DEBUG("Grammar triggered on token %u (`%s`)", token, piece.c_str());
            return;
        } else {
            auto position = std::make_pair(grammar.trigger_buffer.size(), grammar.trigger_buffer.size() + piece.size());
            grammar.trigger_buffer_positions.push_back(std::make_pair(token, position));
            grammar.trigger_buffer += piece;

            if (grammar.trigger_rejected_starts.size() != grammar.trigger_patterns.size()) {
                grammar.trigger_rejected_starts.resize(grammar.trigger_patterns.size());
            }

            // Preserve configured trigger_patterns order (first matching pattern wins).
            for (size_t pi = 0; pi < grammar.trigger_patterns.size(); ++pi) {
                const auto & trigger_pattern = grammar.trigger_patterns[pi];
                auto & rejected_starts = grammar.trigger_rejected_starts[pi];
                const bool is_full_anchored =
                    !trigger_pattern.pattern.empty() &&
                    trigger_pattern.pattern.front() == '^' &&
                    trigger_pattern.pattern.back() == '$';

                bool use_fast_path = rejected_starts.empty();
                while (true) {
                    llama_grammar_trigger_match match;
                    if (use_fast_path) {
                        bool regex_failed = false;
                        try {
                            match = trigger_pattern.find_match(grammar.trigger_buffer);
                        } catch (const std::regex_error &) {
                            // Some std::regex implementations (e.g. MSVC STL) throw error_stack
                            // on long buffers for patterns like (?:.|\s)*$; fall back to our AST
                            // evaluator on the unmodified trigger_buffer.
                            bool ast_ok = false;
                            match = llama_grammar_find_match_with_ast(
                                trigger_pattern, grammar.trigger_buffer, rejected_starts, is_full_anchored, &ast_ok);
                            if (!ast_ok) {
                                throw;
                            }
                            regex_failed = true;
                        }
                        if (match.exhausted) {
                            grammar.awaiting_trigger = false;
                            clear_trigger_state();
                            grammar.stacks.clear();
                            throw std::runtime_error("Lazy grammar trigger search budget exhausted for pattern: " + trigger_pattern.pattern);
                        }
                        if (match.start == std::string::npos) {
                            break;
                        }
                        if (!regex_failed && rejected_starts.count(match.start) != 0) {
                            use_fast_path = false;
                            continue;
                        }
                    } else {
                        match = llama_grammar_find_match_with_ast(
                            trigger_pattern, grammar.trigger_buffer, rejected_starts, is_full_anchored);
                        if (match.exhausted) {
                            grammar.awaiting_trigger = false;
                            clear_trigger_state();
                            grammar.stacks.clear();
                            throw std::runtime_error("Lazy grammar trigger search budget exhausted for pattern: " + trigger_pattern.pattern);
                        }
                        if (match.start == std::string::npos) {
                            break;
                        }
                    }

                    const auto saved_stacks       = grammar.stacks;
                    const auto saved_partial_utf8 = grammar.partial_utf8;
                    size_t mismatch_byte          = std::string::npos;

                    // replay tokens that overlap with [match.start, end)
                    for (const auto & [tok, tok_pos] : grammar.trigger_buffer_positions) {
                        auto [tok_start, tok_end] = tok_pos;
                        if (tok_end <= match.start) {
                            continue;
                        }

                        size_t piece_start = (tok_start < match.start) ? match.start : tok_start; // allow for partial token pieces
                        size_t piece_len   = tok_end - piece_start;
                        auto tok_piece     = grammar.trigger_buffer.substr(piece_start, piece_len);
                        const auto stacks_before_tok       = grammar.stacks;
                        const auto partial_utf8_before_tok = grammar.partial_utf8;
                        try {
                            llama_grammar_accept_token(grammar, tok, tok_piece);
                        } catch (const std::runtime_error &) {
                            mismatch_byte = llama_grammar_find_control_provenance_mismatch(
                                grammar, stacks_before_tok, partial_utf8_before_tok, tok, tok_piece, piece_start, match.end);
                            if (mismatch_byte != std::string::npos) {
                                break;
                            }
                            // Genuine trigger followed by a real grammar violation: leave the grammar
                            // triggered (empty stacks) and propagate the error just like the base path.
                            grammar.awaiting_trigger = false;
                            clear_trigger_state();
                            throw;
                        }
                    }

                    if (mismatch_byte == std::string::npos) {
                        grammar.awaiting_trigger = false;
                        auto constrained_str = grammar.trigger_buffer.substr(match.start);
                        clear_trigger_state();
                        LLAMA_LOG_DEBUG("Grammar triggered on regex: '%s'\n", constrained_str.c_str());
                        return;
                    }

                    // False trigger (ordinary text spelling of a required CONTROL <[token_id]> marker):
                    // restore grammar state, exclude this capture start while keeping the exact
                    // original trigger_buffer intact, and continue searching.
                    grammar.stacks       = saved_stacks;
                    grammar.partial_utf8 = saved_partial_utf8;
                    if (!rejected_starts.insert(match.start).second) {
                        break;
                    }
                    use_fast_path = false;
                }
            }
            LLAMA_LOG_DEBUG("Grammar still awaiting trigger after token %d (`%s`)\n", token, piece.c_str());
            return;
        }
    }

    if (grammar.vocab->is_eog(token)) {
        for (const auto & stack : grammar.stacks) {
            if (stack.empty()) {
                return;
            }
        }
        GGML_ABORT("fatal error");
    }

    llama_grammar_accept_token(grammar, token, piece);
}

void llama_grammar_accept_str(struct llama_grammar & grammar, const std::string & piece) {
    // Note terminating 0 in decoded string
    const auto   decoded     = decode_utf8(piece, grammar.partial_utf8);
    const auto & code_points = decoded.first;

    for (auto it = code_points.begin(), end = code_points.end() - 1; it != end; ++it) {
        llama_grammar_accept(&grammar, *it);
    }

    grammar.partial_utf8 = decoded.second;
    if (grammar.stacks.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece);
    }
}

void llama_grammar_accept_token(struct llama_grammar & grammar, llama_token token, const std::string & piece) {
    // Note terminating 0 in decoded string
    const auto   decoded     = decode_utf8(piece, grammar.partial_utf8);
    const auto & code_points = decoded.first;

    llama_grammar_stacks stacks_new;
    stacks_new.reserve(grammar.stacks.size());

    for (const auto & stack : grammar.stacks) {
        if (stack.empty()) {
            continue;
        }

        const llama_grammar_element * pos = stack.back();

        if (pos->type == LLAMA_GRETYPE_TOKEN || pos->type == LLAMA_GRETYPE_TOKEN_NOT) {
            if (llama_grammar_match_token(pos, token)) {
                llama_grammar_stack new_stack(stack.begin(), stack.end() - 1);
                if (!llama_grammar_is_end_of_sequence(pos + 1)) {
                    new_stack.push_back(pos + 1);
                }
                llama_grammar_advance_stack(grammar.rules, new_stack, stacks_new);
            }
        } else {
            llama_grammar_stacks current_stacks = {stack};

            for (auto it = code_points.begin(), end = code_points.end() - 1; it != end; ++it) {
                llama_grammar_stacks next_stacks;

                for (const auto & cur_stack : current_stacks) {
                    llama_grammar_accept_chr(grammar, cur_stack, *it, next_stacks);
                }

                current_stacks = std::move(next_stacks);
                if (current_stacks.empty()) {
                    break;
                }
            }

            for (auto & surviving_stack : current_stacks) {
                if (std::find(stacks_new.begin(), stacks_new.end(), surviving_stack) == stacks_new.end()) {
                    stacks_new.emplace_back(surviving_stack);
                }
            }
        }
    }

    grammar.stacks = std::move(stacks_new);
    grammar.partial_utf8 = decoded.second;

    if (grammar.stacks.empty()) {
        throw std::runtime_error("Unexpected empty grammar stack after accepting piece: " + piece + " (" + std::to_string(token) + ")");
    }
}

