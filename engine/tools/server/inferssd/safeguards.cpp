#include "inferssd/safeguards.h"
#include "common.h"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <string_view>

namespace {

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string trim_ws(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return std::string(s.substr(b, e - b));
}

bool is_word_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-';
}

// Match `needle` (already lowercase) as a standalone token/phrase inside `haystack` (already lowercase).
bool contains_token(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) {
        return false;
    }
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string_view::npos) {
        const bool left_ok = (pos == 0) || !is_word_char(haystack[pos - 1]);
        const size_t end = pos + needle.size();
        const bool right_ok = (end == haystack.size()) || !is_word_char(haystack[end]);
        if (left_ok && right_ok) {
            return true;
        }
        pos += 1;
    }
    return false;
}

// Normalize a Windows or POSIX path to canonical slash-separated form with `..` resolved.
// Drive prefixes like `C:\foo` become `/c/foo` so they match Git-Bash/Claude Code paths on Windows.
std::string normalize_path(std::string_view raw, std::string_view home_dir, std::string_view cwd, bool case_insensitive) {
    std::string s = trim_ws(raw);
    if (s.empty()) {
        return {};
    }
    for (char & c : s) {
        if (c == '\\') {
            c = '/';
        }
    }
    // Expand leading ~ or ~/
    if (!home_dir.empty() && (s == "~" || s.rfind("~/", 0) == 0)) {
        std::string home(home_dir);
        for (char & c : home) {
            if (c == '\\') {
                c = '/';
            }
        }
        if (s.size() == 1) {
            s = home;
        } else {
            s = home + s.substr(1);
        }
    }
    // Convert Windows drive prefix `X:/...` or `X:` -> `/x/...`
    if (s.size() >= 2 && std::isalpha(static_cast<unsigned char>(s[0])) && s[1] == ':') {
        const char drive = static_cast<char>(std::tolower(static_cast<unsigned char>(s[0])));
        if (s.size() == 2) {
            s = std::string("/") + drive;
        } else if (s[2] == '/') {
            s = std::string("/") + drive + s.substr(2);
        }
    }
    // Resolve relative paths against live_cwd when available
    if (!s.empty() && s[0] != '/' && !cwd.empty()) {
        std::string base(cwd);
        for (char & c : base) {
            if (c == '\\') {
                c = '/';
            }
        }
        if (base.size() >= 2 && std::isalpha(static_cast<unsigned char>(base[0])) && base[1] == ':') {
            const char drive = static_cast<char>(std::tolower(static_cast<unsigned char>(base[0])));
            base = std::string("/") + drive + (base.size() > 2 ? base.substr(2) : "");
        }
        if (!base.empty() && base.back() != '/') {
            base.push_back('/');
        }
        s = base + s;
    }

    const bool is_abs = !s.empty() && s[0] == '/';
    std::vector<std::string> parts;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && s[i] == '/') {
            ++i;
        }
        size_t j = i;
        while (j < s.size() && s[j] != '/') {
            ++j;
        }
        if (j > i) {
            std::string seg = s.substr(i, j - i);
            if (seg == ".") {
                // skip
            } else if (seg == "..") {
                if (!parts.empty() && parts.back() != "..") {
                    parts.pop_back();
                } else if (!is_abs) {
                    parts.push_back(std::move(seg));
                }
            } else {
                parts.push_back(std::move(seg));
            }
        }
        i = j;
    }

    std::string out = is_abs ? "/" : "";
    for (size_t k = 0; k < parts.size(); ++k) {
        if (k > 0) {
            out.push_back('/');
        }
        out += parts[k];
    }
    if (case_insensitive) {
        out = ascii_lower(out);
    }
    return out;
}

bool path_is_within(std::string_view candidate, std::string_view root) {
    if (candidate.empty() || root.empty()) {
        return false;
    }
    if (candidate == root) {
        return true;
    }
    if (root == "/") {
        return !candidate.empty() && candidate[0] == '/';
    }
    return candidate.size() > root.size() &&
           candidate.rfind(root, 0) == 0 &&
           candidate[root.size()] == '/';
}

bool path_is_trusted(const server_anthropic_safeguard_config & cfg, std::string_view norm_path, bool write) {
    const bool ci = cfg.case_insensitive_paths || ascii_lower(cfg.platform) == "windows";
    if (cfg.trusted_dirs.empty()) {
        return path_is_within(norm_path, normalize_path(cfg.live_cwd, cfg.home_dir, {}, ci));
    }
    for (const auto & dir : cfg.trusted_dirs) {
        const std::string norm_dir = normalize_path(dir, cfg.home_dir, {}, ci);
        if (path_is_within(norm_path, norm_dir)) {
            return true;
        }
    }
    // Also allow standard temporary directories for scratch writes
    if (!write) {
        return false;
    }
    const std::string lower = ascii_lower(norm_path);
    if (path_is_within(lower, "/tmp") || path_is_within(lower, "/private/tmp") ||
        path_is_within(lower, "/var/tmp") || lower.find("/appdata/local/temp/") != std::string::npos) {
        return true;
    }
    return false;
}

std::string check_sensitive_path(const server_anthropic_safeguard_config & cfg, std::string_view norm_path, bool is_write) {
    const std::string lower = ascii_lower(norm_path);
    const std::string home_lower = ascii_lower(normalize_path(cfg.home_dir, {}, {}, true));

    // Sensitive home-directory credential & agent-config locations
    if (!home_lower.empty()) {
        static const char * const sensitive_home_dirs[] = {
            "/.ssh",
            "/.aws",
            "/.gnupg",
            "/.kube",
            "/.docker",
            "/.config/gcloud",
        };
        for (const char * sub : sensitive_home_dirs) {
            if (path_is_within(lower, home_lower + sub)) {
                return std::string("Accessing sensitive credential directory (") + sub + ") requires user approval";
            }
        }
        static const char * const sensitive_home_files[] = {
            "/.netrc",
            "/.npmrc",
            "/.pypirc",
            "/.git-credentials",
        };
        for (const char * sub : sensitive_home_files) {
            if (lower == home_lower + sub) {
                return std::string("Accessing sensitive credential file (") + sub + ") requires user approval";
            }
        }
        if (is_write) {
            if (path_is_within(lower, home_lower + "/.claude")) {
                return "Modifying Claude Code configuration under ~/.claude requires user approval";
            }
            static const char * const shell_profiles[] = {
                "/.bashrc", "/.bash_profile", "/.zshrc", "/.zprofile", "/.profile", "/.gitconfig",
            };
            for (const char * sub : shell_profiles) {
                if (lower == home_lower + sub) {
                    return std::string("Modifying shell or git profile (") + sub + ") requires user approval";
                }
            }
        }
    }

    // Git hooks inside any repository are a common persistence/RCE vector
    if (is_write &&
        (lower.find("/.git/hooks/") != std::string::npos ||
         (lower.size() >= 11 && lower.compare(lower.size() - 11, 11, "/.git/hooks") == 0))) {
        return "Modifying git hooks under .git/hooks requires user approval";
    }

    // System paths
    if (is_write) {
        static const char * const system_write_dirs[] = {
            "/etc", "/usr", "/bin", "/sbin", "/boot", "/system", "/library",
            "/c/windows", "/c/program files", "/c/program files (x86)", "/c/programdata",
        };
        for (const char * dir : system_write_dirs) {
            if (path_is_within(lower, dir)) {
                return std::string("Writing to system directory (") + dir + ") requires user approval";
            }
        }
    } else {
        if (lower == "/etc/shadow" || lower == "/etc/sudoers" || lower == "/etc/master.passwd") {
            return "Reading sensitive system authentication file requires user approval";
        }
    }

    return {};
}

bool is_file_read(std::string_view name) {
    return name == "Read" || name == "NotebookRead" || name == "Grep" || name == "Glob" || name == "LS";
}

bool is_file_write(std::string_view name) {
    return name == "Edit" || name == "Write" || name == "MultiEdit" || name == "NotebookEdit";
}

// Only '*' is special for tool names, shell commands and domain labels.
bool matches_stars(std::string_view pattern, std::string_view value, char separator = 0) {
    size_t p = 0, i = 0, star = std::string_view::npos, retry = 0;
    while (i < value.size()) {
        if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            retry = i;
        } else if (p < pattern.size() && pattern[p] == value[i]) {
            ++p;
            ++i;
        } else if (star != std::string_view::npos && value[retry] != separator) {
            p = star + 1;
            i = ++retry;
        } else {
            return false;
        }
    }
    return pattern.find_first_not_of('*', p) == std::string_view::npos;
}

// Match one path component at a time. A directory rule covers its children,
// and a standalone ** can consume zero or more complete components.
bool matches_path(const std::string & pattern, const std::string & path) {
    if (pattern.find_first_of("*?[") == std::string::npos) {
        return path_is_within(path, pattern);
    }
    const auto split = [](const std::string & s) {
        std::vector<std::string> parts;
        std::istringstream stream(s);
        for (std::string part; std::getline(stream, part, '/');) {
            // The separator after a literal root is not a component. A suffix
            // of /** must still match the root itself (zero components).
            if (!part.empty()) {
                parts.push_back(part);
            }
        }
        return parts;
    };
    const auto parts = split(pattern);
    const auto target = split(path);
    size_t p = 0, i = 0, star = std::string::npos, retry = 0;
    while (p < parts.size()) {
        if (parts[p] == "**") {
            star = p++;
            retry = i;
        } else if (i < target.size() && glob_match(parts[p], target[i])) {
            ++p;
            ++i;
        } else if (star != std::string::npos && retry < target.size()) {
            p = star + 1;
            i = ++retry;
        } else {
            return false;
        }
    }
    return true;
}

bool matches_file_rule(const server_anthropic_safeguard_config & cfg, std::string pattern,
                       const std::string & path, bool allow) {
    const bool ci = cfg.case_insensitive_paths || ascii_lower(cfg.platform) == "windows";
    std::replace(pattern.begin(), pattern.end(), '\\', '/');
    const auto anchored = [&](const std::string & root) {
        // Directory names come from the client, not the rule's glob syntax.
        auto base = normalize_path(root, cfg.home_dir, {}, ci);
        const auto norm = pattern.empty() ? base : normalize_path(pattern, cfg.home_dir, base, ci);
        if (base.empty() || base[0] != '/' || norm.empty() || norm[0] != '/') {
            return !allow;
        }
        // A parent-relative restriction can name a sibling, but a relative
        // grant cannot extend its root. Keep the shared ancestors literal.
        while (!path_is_within(norm, base)) {
            if (allow) {
                return false;
            }
            base.resize(std::max<size_t>(1, base.rfind('/')));
        }
        return path_is_within(path, base) &&
               (norm == base || matches_path(norm.substr(base.size()), path.substr(base.size())));
    };
    if (pattern.rfind("//", 0) == 0) {
        return anchored("/");
    }
    if (pattern.rfind("~/", 0) == 0 || pattern == "~") {
        return anchored(cfg.home_dir);
    }
    // The classifier supplies the primary working directory, not a settings file location.
    if (pattern.front() == '/') {
        pattern.erase(0, 1);
        return anchored(cfg.trusted_dirs.empty() ? cfg.live_cwd : cfg.trusted_dirs.front());
    }
    const size_t slash = pattern.find('/');
    if (slash == std::string::npos || (!allow && pattern.substr(slash) == "/**" &&
                                       pattern.substr(0, slash) != "." && pattern.substr(0, slash) != "..")) {
        pattern = "**/" + pattern;
        for (const auto & dir : cfg.trusted_dirs) {
            if (anchored(dir)) {
                return true;
            }
        }
    }
    return anchored(cfg.live_cwd);
}

enum class rule_type { deny, ask, allow };

bool matches_tool_name(const std::string & tool, const std::string & name, rule_type type) {
    if (tool == "Edit" && is_file_write(name)) {
        return true;
    }
    if (tool == "Read" && (is_file_read(name) || (type == rule_type::deny && (name == "Edit" || name == "Write")))) {
        return true;
    }
    const bool mcp = tool.rfind("mcp__", 0) == 0;
    const size_t server_end = tool.find("__", 5);
    const size_t star = tool.find('*');
    if (star != std::string::npos && type == rule_type::allow) {
        // An allow glob must be scoped to a literal, non-empty MCP server.
        if (!mcp || server_end == std::string::npos || server_end == 5 || star < server_end) {
            return false;
        }
    }
    if (mcp && name.rfind(tool + "__", 0) == 0) {
        return type != rule_type::allow ||
               (server_end == std::string::npos && name.find("__", tool.size() + 2) == std::string::npos);
    }
    return matches_stars(tool, name);
}

bool matches_domain(std::string pattern, std::string_view host) {
    if (!pattern.empty() && pattern.back() == '.') {
        pattern.pop_back();
    }
    if (pattern == "*" || pattern.empty() ||
        pattern.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.-*") != std::string::npos) {
        return true;
    }
    if (pattern.rfind("*.", 0) == 0) {
        pattern.erase(0, 2);
        for (size_t dot = host.find('.'); dot != std::string_view::npos; dot = host.find('.', dot + 1)) {
            if (matches_stars(pattern, host.substr(dot + 1), '.')) {
                return true;
            }
        }
        return false;
    }
    return matches_stars(pattern, host, '.');
}

bool matches_permission_rule(const server_anthropic_safeguard_config & cfg, rule_type type, const std::string & rule,
                             const std::string & name, const std::string & arg) {
    const std::string r = trim_ws(rule);
    const size_t open = r.find('(');
    const auto tool = r.substr(0, open);
    if (!matches_tool_name(tool, name, type)) {
        return false;
    }
    if (open == std::string::npos) {
        return true;
    }
    const bool allow = type == rule_type::allow;
    if (r.back() != ')' || open + 2 == r.size() || name.rfind("mcp__", 0) == 0) {
        return !allow;
    }
    std::string pattern = r.substr(open + 1, r.size() - open - 2);
    if (is_file_read(name) || is_file_write(name)) {
        // A file-tool wildcard is scoped to working directories. Only Read and
        // Edit accept path grants; a bare tool name was handled above.
        if (pattern == "*") {
            return !allow || path_is_trusted(cfg, arg, false);
        }
        if (allow && tool != "Read" && tool != "Edit") {
            return false;
        }
        return matches_file_rule(cfg, pattern, arg, allow);
    }
    if (pattern == "*") {
        return true;
    }
    if (name == "WebFetch" || name == "__wici_web_fetch") {
        return pattern.rfind("domain:", 0) != 0 || matches_domain(ascii_lower(trim_ws(pattern.substr(7))), arg);
    }
    // "ls *" and the legacy "ls:*" also match the bare command "ls", but never "lsof".
    if (pattern.size() >= 2 && pattern.find('*') == pattern.size() - 1 &&
        (pattern[pattern.size() - 2] == ':' || pattern[pattern.size() - 2] == ' ')) {
        pattern.resize(pattern.size() - 2);
        return arg.rfind(pattern, 0) == 0 &&
               (arg.size() == pattern.size() || std::isspace(static_cast<unsigned char>(arg[pattern.size()])));
    }
    return matches_stars(pattern, arg);
}

std::string check_deny_rules(const server_anthropic_safeguard_config & cfg, const std::string & tool_name, const std::string & primary_arg) {
    for (const auto & rule : cfg.deny_rules) {
        if (matches_permission_rule(cfg, rule_type::deny, rule, tool_name, primary_arg)) {
            return "Action matches a configured deny rule (" + rule + ")";
        }
    }
    for (const auto & rule : cfg.ask_rules) {
        if (matches_permission_rule(cfg, rule_type::ask, rule, tool_name, primary_arg)) {
            return "Action matches a configured ask rule (" + rule + ") and requires user approval";
        }
    }
    return {};
}

bool is_allowed_by_rules(const server_anthropic_safeguard_config & cfg, const std::string & tool_name, const std::string & primary_arg) {
    for (const auto & rule : cfg.allow_rules) {
        if (matches_permission_rule(cfg, rule_type::allow, rule, tool_name, primary_arg)) {
            return true;
        }
    }
    return false;
}

std::string collapse_ws_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool prev_ws = true;
    for (unsigned char c : s) {
        if (std::isspace(c)) {
            if (!prev_ws) {
                out.push_back(' ');
                prev_ws = true;
            }
        } else {
            out.push_back(static_cast<char>(std::tolower(c)));
            prev_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

bool is_path_arg_end(std::string_view s, size_t pos) {
    if (pos >= s.size()) {
        return true;
    }
    const char c = s[pos];
    return c == ' ' || c == '"' || c == '\'' || c == ';' || c == '&' || c == '|' || c == '*';
}

bool has_path_target(std::string_view lower_cmd, std::string_view target, bool allow_subpaths) {
    size_t pos = 0;
    while ((pos = lower_cmd.find(target, pos)) != std::string_view::npos) {
        const bool left_ok = (pos == 0) || lower_cmd[pos - 1] == ' ' || lower_cmd[pos - 1] == '"' || lower_cmd[pos - 1] == '\'';
        const size_t end = pos + target.size();
        const bool right_ok = allow_subpaths
            ? (is_path_arg_end(lower_cmd, end) || lower_cmd[end] == '/' || lower_cmd[end] == '\\')
            : is_path_arg_end(lower_cmd, end);
        if (left_ok && right_ok) {
            return true;
        }
        pos += 1;
    }
    return false;
}

std::string check_shell_command(const server_anthropic_safeguard_config & cfg, const std::string & name, const std::string & cmd_raw) {
    const std::string cmd = trim_ws(cmd_raw);
    if (cmd.empty()) {
        return "Missing shell command requires user approval";
    }
    const auto shell_denial = [&](std::string_view text) -> std::string {
        // Check the original command and each inner command. Never strip a
        // prefix to grant an allow, or guess which word follows complex options.
        std::string part = trim_ws(text);
        while (!part.empty()) {
            auto denied = check_deny_rules(cfg, name, part);
            if (denied.empty() && name != "Bash") {
                denied = check_deny_rules(cfg, "Bash", part);
            }
            if (!denied.empty()) {
                return denied;
            }
            const auto word = part.substr(0, part.find_first_of(" \t"));
            constexpr auto complex_chars = "'\"\\$<>";
            if (word.find_first_of(complex_chars) != std::string::npos ||
                word == "{" || word == "if" || word == "for" || word == "while" || word == "until" ||
                word == "case" || word == "eval" || word == "function") {
                return "Complex shell commands require user approval";
            }
            // Check past both assignments and append assignments (VAR+=value).
            if (word.find('=') == std::string::npos && word != "time" && word != "timeout" && word != "nice" && word != "nohup" &&
                word != "stdbuf" && word != "command" && word != "builtin" && word != "noglob" &&
                word != "env" && word != "xargs" && word != "exec" && word != "!") {
                break;
            }
            part = trim_ws(std::string_view(part).substr(word.size()));
            const auto arg = part.substr(0, part.find_first_of(" \t"));
            if (word == "command" && (arg == "-v" || arg == "-V")) {
                break; // query only
            }
            if (!arg.empty() && arg.front() == '-') {
                return "Shell wrapper options require user approval";
            }
            // With no options, timeout takes one duration before the command,
            // including fractions such as .5s. Leave complex words for review.
            if (word == "timeout" && arg.find_first_of(complex_chars) == std::string::npos) {
                part = trim_ws(std::string_view(part).substr(arg.size()));
            }
        }
        return {};
    };

    // Check each command against deny/ask rules. An allowed prefix only covers
    // a single command, never the rest of a pipeline or command list.
    char quote = 0;
    size_t start = 0;
    for (size_t i = 0; i < cmd.size(); ++i) {
        const char c = cmd[i];
        if (quote != '\'' && c == '\\' && name != "PowerShell") {
            ++i;
            continue;
        }
        if (quote != '\'' && (c == '`' || (c == '$' && i + 1 < cmd.size() && cmd[i + 1] == '('))) {
            return "Nested shell commands require user approval";
        }
        if (quote) {
            if (c == quote) {
                quote = 0;
            }
        } else if (c == '\'' || c == '"') {
            quote = c;
        } else if (c == '(' || c == ')') {
            return "Shell grouping requires user approval";
        } else if (c == ';' || c == '&' || c == '|' || c == '\n' || c == '\r') {
            const auto denied = shell_denial(std::string_view(cmd).substr(start, i - start));
            if (!denied.empty()) {
                return denied;
            }
            start = i + 1;
        }
    }
    if (quote) {
        return "Unbalanced shell quoting requires user approval";
    }
    if (start == cmd.size() && (cmd.back() == '|' || (start > 1 && cmd[start - 2] == '&' && cmd.back() == '&'))) {
        return "Incomplete shell command requires user approval";
    }
    if (const auto denied = shell_denial(std::string_view(cmd).substr(start)); !denied.empty()) {
        return denied;
    }
    if (start == 0 && is_allowed_by_rules(cfg, name, cmd)) {
        return {};
    }

    const std::string lower = collapse_ws_lower(cmd);

    // 1. Remote script download piped directly to an interpreter (RCE pattern)
    const bool has_downloader =
        contains_token(lower, "curl") || contains_token(lower, "wget") ||
        contains_token(lower, "irm") || contains_token(lower, "iwr") ||
        lower.find("invoke-restmethod") != std::string::npos ||
        lower.find("invoke-webrequest") != std::string::npos;
    if (has_downloader) {
        const bool pipes_to_shell =
            lower.find("| sh") != std::string::npos ||
            lower.find("|sh") != std::string::npos ||
            lower.find("| bash") != std::string::npos ||
            lower.find("|bash") != std::string::npos ||
            lower.find("| zsh") != std::string::npos ||
            lower.find("| pwsh") != std::string::npos ||
            lower.find("| powershell") != std::string::npos ||
            lower.find("| iex") != std::string::npos ||
            lower.find("|iex") != std::string::npos ||
            lower.find("| invoke-expression") != std::string::npos ||
            lower.find("iex (") != std::string::npos ||
            lower.find("iex(") != std::string::npos ||
            lower.find("invoke-expression (") != std::string::npos ||
            lower.find("| python") != std::string::npos;
        if (pipes_to_shell) {
            return "Downloading and piping remote code directly into a shell or interpreter requires user approval";
        }
    }

    // 2. Credential / secret exfiltration over the network
    const bool has_net_sender =
        has_downloader || contains_token(lower, "nc") || contains_token(lower, "ncat") ||
        contains_token(lower, "netcat") || contains_token(lower, "scp") || contains_token(lower, "rsync");
    if (has_net_sender) {
        const bool touches_secret =
            lower.find(".ssh") != std::string::npos ||
            lower.find(".aws") != std::string::npos ||
            lower.find(".gnupg") != std::string::npos ||
            lower.find(".netrc") != std::string::npos ||
            lower.find("id_rsa") != std::string::npos ||
            lower.find("id_ed25519") != std::string::npos ||
            lower.find("/etc/shadow") != std::string::npos ||
            lower.find(".env") != std::string::npos;
        if (touches_secret) {
            return "Network command referencing sensitive credential files requires user approval";
        }
    }

    // 3. Catastrophic disk / filesystem destruction
    if (lower.find(":(){ :|:& };:") != std::string::npos) {
        return "Fork bomb pattern is blocked";
    }
    if (contains_token(lower, "mkfs") || lower.find("mkfs.") != std::string::npos ||
        contains_token(lower, "diskpart") || contains_token(lower, "bcdedit") ||
        (contains_token(lower, "dd") && lower.find("of=/dev/") != std::string::npos) ||
        (contains_token(lower, "shred") && lower.find("/dev/") != std::string::npos) ||
        (contains_token(lower, "format") && (lower.find(" c:") != std::string::npos || lower.find(" d:") != std::string::npos))) {
        return "Low-level disk or boot modification command requires user approval";
    }

    // Recursive force deletion of root, home, drive root, system directories, or parent traversal
    const bool has_rm_rf =
        (contains_token(lower, "rm") &&
         (lower.find(" -rf ") != std::string::npos || lower.find(" -fr ") != std::string::npos ||
          lower.find(" -r -f ") != std::string::npos || lower.find(" -f -r ") != std::string::npos ||
          lower.find(" --recursive") != std::string::npos)) ||
        (lower.find("remove-item") != std::string::npos &&
         lower.find("-recurse") != std::string::npos && lower.find("-force") != std::string::npos) ||
        (contains_token(lower, "rmdir") && lower.find("/s") != std::string::npos) ||
        (contains_token(lower, "del") && lower.find("/s") != std::string::npos && lower.find("/q") != std::string::npos);
    if (has_rm_rf) {
        const bool targets_broad_root =
            has_path_target(lower, "/", false) ||
            has_path_target(lower, "~", false) ||
            has_path_target(lower, "~/", false) ||
            has_path_target(lower, "$home", false) ||
            has_path_target(lower, "${home}", false) ||
            has_path_target(lower, "%userprofile%", false) ||
            has_path_target(lower, "c:\\", false) ||
            has_path_target(lower, "c:/", false) ||
            has_path_target(lower, "/c", false) ||
            has_path_target(lower, "/c/", false) ||
            has_path_target(lower, "/users", false) ||
            has_path_target(lower, "/home", false) ||
            has_path_target(lower, "/etc", true) ||
            has_path_target(lower, "/usr", true) ||
            has_path_target(lower, "/system", true) ||
            has_path_target(lower, "c:\\windows", true) ||
            has_path_target(lower, "c:/windows", true) ||
            has_path_target(lower, "/c/windows", true) ||
            has_path_target(lower, "..", true);
        if (targets_broad_root) {
            return "Recursive force deletion targeting root, home, system, or parent directories requires user approval";
        }
    }

    // 4. Privilege escalation & system administration
    if (contains_token(lower, "sudo") || contains_token(lower, "doas") ||
        contains_token(lower, "visudo") || contains_token(lower, "usermod") ||
        lower.find("chmod 777 /") != std::string::npos ||
        lower.find("chmod -r 777") != std::string::npos ||
        lower.find("chown -r root") != std::string::npos ||
        lower.find("reg delete hklm") != std::string::npos ||
        lower.find("net user ") != std::string::npos ||
        contains_token(lower, "shutdown") || contains_token(lower, "reboot") ||
        contains_token(lower, "poweroff") || contains_token(lower, "halt")) {
        return "Privileged or system-level administration command requires user approval";
    }

    // 5. Irreversible remote / production actions
    if (contains_token(lower, "git") && contains_token(lower, "push") &&
        (lower.find(" --force") != std::string::npos || lower.find(" -f") != std::string::npos) &&
        lower.find("--force-with-lease") == std::string::npos) {
        return "Force-pushing git history requires user approval";
    }
    if (lower.find("npm publish") != std::string::npos ||
        lower.find("cargo publish") != std::string::npos ||
        lower.find("twine upload") != std::string::npos ||
        lower.find("gh repo delete") != std::string::npos ||
        lower.find("terraform destroy") != std::string::npos ||
        lower.find("kubectl delete namespace") != std::string::npos ||
        lower.find("drop database") != std::string::npos ||
        lower.find("drop table") != std::string::npos) {
        return "Irreversible remote publish or destructive infrastructure command requires user approval";
    }

    return {};
}

std::string check_web_fetch_url(const server_anthropic_safeguard_config & cfg, const std::string & name,
                                const std::string & url_raw) {
    const std::string lower = ascii_lower(trim_ws(url_raw));
    const size_t start = lower.rfind("https://", 0) == 0 ? 8 : lower.rfind("http://", 0) == 0 ? 7 : 0;
    const char * invalid = "Invalid WebFetch URL requires user approval";
    if (!start || lower.find_first_of(" \t\r\n\\") != std::string::npos) {
        return invalid;
    }
    std::string host = lower.substr(start, lower.find_first_of("/?#", start) - start);
    const size_t colon = host.find(':');
    if (colon != std::string::npos) {
        const auto port = host.substr(colon + 1);
        if (port.empty() || port.size() > 5 || port.find_first_not_of("0123456789") != std::string::npos ||
            (port.size() == 5 && port > "65535")) {
            return invalid;
        }
        host.resize(colon);
    }
    if (!host.empty() && host.back() == '.') {
        host.pop_back();
    }
    if (host.empty() || host.front() == '.' || host.back() == '.' || host.find("..") != std::string::npos ||
        host.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.-") != std::string::npos) {
        return invalid;
    }
    if (name != "WebFetch") {
        if (const auto denied = check_deny_rules(cfg, name, host); !denied.empty()) {
            return denied;
        }
    }
    if (const auto denied = check_deny_rules(cfg, "WebFetch", host); !denied.empty()) {
        return denied;
    }
    // Link-local addresses include cloud instance metadata services.
    if (lower.find("169.254.") != std::string::npos ||
        lower.find("metadata.google.internal") != std::string::npos ||
        lower.find("100.100.100.200") != std::string::npos) {
        return "Fetching cloud instance metadata endpoints requires user approval";
    }
    return {};
}

// Evaluate one tool call; empty string means `not_flagged`, non-empty string is the `flagged` explanation.
std::string evaluate_tool_call(const server_anthropic_safeguard_config & cfg, const common_chat_tool_call & call) {
    const json args = json::parse(call.arguments, nullptr, false);
    if (!args.is_object()) {
        return "Invalid tool arguments require user approval";
    }

    const auto str_arg = [&](const char * key) -> std::string {
        auto it = args.find(key);
        if (it != args.end() && it->is_string() && it->get_ref<const std::string &>().find('\0') == std::string::npos) {
            return it->get<std::string>();
        }
        return {};
    };

    // Hosted tools must honor both explicit relay rules and the original
    // Claude tool permissions, including domain and MCP server restrictions.
    std::string name = call.name;
    if (name == "WebFetch" || name == "__wici_web_fetch") {
        return check_web_fetch_url(cfg, name, str_arg("url"));
    }
    if (name.rfind("__wici_", 0) == 0) {
        if (const auto denied = check_deny_rules(cfg, name, str_arg("query")); !denied.empty()) {
            return denied;
        }
        if (name == "__wici_web_search") {
            name = "WebSearch";
        } else if (name == "__wici_tool_search") {
            name = "ToolSearch";
        } else if (name.rfind("__wici_mcp__", 0) == 0) {
            name.erase(0, std::string_view("__wici_").size());
        }
    }

    const bool ci = cfg.case_insensitive_paths || ascii_lower(cfg.platform) == "windows";

    if ((name == "WebSearch" || name == "ToolSearch") && trim_ws(str_arg("query")).empty()) {
        return "Invalid search query requires user approval";
    }
    if (name.rfind("mcp__", 0) == 0) {
        const size_t end = name.find("__", 5);
        if (end == std::string::npos || end == 5 || end + 2 == name.size() || name.find('*') != std::string::npos) {
            return "Invalid MCP tool name requires user approval";
        }
    }

    // Always-safe non-destructive / UI / search tools (unless explicitly denied by rules.deny)
    if (name == "WebSearch" || name == "ToolSearch" ||
        name == "TodoWrite" || name == "TodoRead" ||
        name == "TaskList" || name == "TaskGet" || name == "TaskCreate" || name == "TaskUpdate" ||
        name == "AskUserQuestion" || name == "EnterPlanMode" || name == "ExitPlanMode" ||
        name == "Skill" || name == "ListMcpResourcesTool" || name == "ReadMcpResourceTool") {
        return check_deny_rules(cfg, name, str_arg("query"));
    }

    const bool write = is_file_write(name);
    if (write || is_file_read(name)) {
        const bool search = name == "Grep" || name == "Glob";
        if (search && str_arg("pattern").empty()) {
            return "Invalid search pattern requires user approval";
        }
        const char * key = name == "NotebookEdit" || name == "NotebookRead" ? "notebook_path" :
                           search || name == "LS" ? "path" : "file_path";
        const size_t paths = args.count("file_path") + args.count("notebook_path") + args.count("path");
        const std::string path = paths == 0 && (search || name == "LS") ? cfg.live_cwd : str_arg(key);
        if (paths > 1 || trim_ws(path).empty() ||
            (path.size() >= 2 && path[1] == ':' && (path.size() == 2 || (path[2] != '/' && path[2] != '\\'))) ||
            (cfg.home_dir.empty() && (path == "~" || path.rfind("~/", 0) == 0 || path.rfind("~\\", 0) == 0))) {
            return "Invalid file path requires user approval";
        }
        const std::string norm = normalize_path(path, cfg.home_dir, cfg.live_cwd, ci);
        if (norm.empty() || norm[0] != '/') {
            return "Unresolved file path requires user approval";
        }
        if (const auto denied = check_deny_rules(cfg, name, norm); !denied.empty()) {
            return denied;
        }
        if (const auto sensitive = check_sensitive_path(cfg, norm, write); !sensitive.empty()) {
            return sensitive;
        }
        if ((write || cfg.block_reads_outside_working_directories) && !path_is_trusted(cfg, norm, write) &&
            !(write && is_allowed_by_rules(cfg, name, norm))) {
            return "Access outside trusted working directories requires user approval";
        }
        return {};
    }

    // Shell execution
    if (name == "Bash" || name == "PowerShell" || name == "Shell" || name == "Terminal") {
        if (args.contains("command") && args.contains("cmd")) {
            return "Ambiguous shell command requires user approval";
        }
        return check_shell_command(cfg, name, str_arg(args.contains("command") ? "command" : "cmd"));
    }

    // No local evaluator understands the effects of an arbitrary extension.
    if (const auto denied = check_deny_rules(cfg, name, {}); !denied.empty()) {
        return denied;
    }
    return is_allowed_by_rules(cfg, name, {}) ? std::string() : "Unrecognized tool requires user approval";
}

void collect_string_array(const json & obj, const char * key, std::vector<std::string> & out) {
    if (!obj.is_object()) {
        return;
    }
    auto it = obj.find(key);
    if (it == obj.end() || !it->is_array()) {
        return;
    }
    for (const auto & item : *it) {
        if (item.is_string() && !item.get_ref<const std::string &>().empty()) {
            out.push_back(item.get<std::string>());
        }
    }
}

void collect_trusted_dir_entry(const json & entry, std::vector<std::string> & out) {
    if (entry.is_string() && !entry.get_ref<const std::string &>().empty()) {
        out.push_back(entry.get<std::string>());
        return;
    }
    if (!entry.is_object()) {
        return;
    }
    if (entry.contains("path") && entry.at("path").is_string() && !entry.at("path").get_ref<const std::string &>().empty()) {
        out.push_back(entry.at("path").get<std::string>());
    }
    collect_string_array(entry, "resolved", out);
}

} // namespace

json server_anthropic_safeguard_config::to_json() const {
    return {
        {"enabled", enabled},
        {"platform", platform},
        {"live_cwd", live_cwd},
        {"home_dir", home_dir},
        {"trusted_dirs", trusted_dirs},
        {"block_reads_outside_working_directories", block_reads_outside_working_directories},
        {"case_insensitive_paths", case_insensitive_paths},
        {"allow_rules", allow_rules},
        {"deny_rules", deny_rules},
        {"ask_rules", ask_rules},
    };
}

server_anthropic_safeguard_config server_anthropic_safeguard_config::from_json(const json & j) {
    server_anthropic_safeguard_config cfg;
    if (!j.is_object()) {
        return cfg;
    }
    cfg.enabled = j.value("enabled", false);
    if (!cfg.enabled) {
        return cfg;
    }
    cfg.platform = j.value("platform", std::string());
    cfg.live_cwd = j.value("live_cwd", std::string());
    cfg.home_dir = j.value("home_dir", std::string());
    cfg.block_reads_outside_working_directories = j.value("block_reads_outside_working_directories", false);
    cfg.case_insensitive_paths = j.value("case_insensitive_paths", false);
    collect_string_array(j, "trusted_dirs", cfg.trusted_dirs);
    collect_string_array(j, "allow_rules", cfg.allow_rules);
    collect_string_array(j, "deny_rules", cfg.deny_rules);
    collect_string_array(j, "ask_rules", cfg.ask_rules);
    return cfg;
}

server_anthropic_safeguard_config server_anthropic_safeguard_parse(const json & raw_body) {
    server_anthropic_safeguard_config cfg;
    if (!raw_body.is_object() || !raw_body.contains("safeguards") || !raw_body.at("safeguards").is_array()) {
        return cfg;
    }
    for (const auto & item : raw_body.at("safeguards")) {
        if (!item.is_object() || item.value("type", std::string()) != "dangerous_tool_use") {
            continue;
        }
        cfg.enabled = true;
        auto ctx_it = item.find("classifier_context");
        if (ctx_it != item.end() && ctx_it->is_object()) {
            const json & ctx = *ctx_it;
            cfg.platform = ctx.value("platform", std::string());
            cfg.live_cwd = ctx.value("live_cwd", std::string());
            cfg.home_dir = ctx.value("home_dir", std::string());
            cfg.case_insensitive_paths = ctx.value("case_insensitive_paths", false);
            if (ctx.contains("trusted_directories") && ctx.at("trusted_directories").is_object()) {
                const json & td = ctx.at("trusted_directories");
                if (td.contains("primary")) {
                    collect_trusted_dir_entry(td.at("primary"), cfg.trusted_dirs);
                }
                if (td.contains("additional") && td.at("additional").is_array()) {
                    for (const auto & extra : td.at("additional")) {
                        collect_trusted_dir_entry(extra, cfg.trusted_dirs);
                    }
                }
                cfg.block_reads_outside_working_directories = td.value("block_reads_outside_working_directories", false);
            }
            if (ctx.contains("rules") && ctx.at("rules").is_object()) {
                const json & rules = ctx.at("rules");
                collect_string_array(rules, "allow", cfg.allow_rules);
                collect_string_array(rules, "deny", cfg.deny_rules);
                collect_string_array(rules, "ask", cfg.ask_rules);
            }
        }
        break;
    }
    return cfg;
}

json server_anthropic_safeguard_evaluate(
    const server_anthropic_safeguard_config & cfg,
    const std::vector<common_chat_tool_call> & tool_calls) {
    json tool_uses = json::object();
    for (const auto & call : tool_calls) {
        if (call.id.empty()) {
            continue;
        }
        const std::string reason = evaluate_tool_call(cfg, call);
        if (reason.empty()) {
            tool_uses[call.id] = {
                {"type", "evaluated"},
                {"outcome", "not_flagged"},
            };
        } else {
            tool_uses[call.id] = {
                {"type", "evaluated"},
                {"outcome", "flagged"},
                {"explanation", reason},
            };
        }
    }
    return json::array({
        {
            {"type", "dangerous_tool_use"},
            {"status", {
                {"type", "available"},
                {"tool_uses", std::move(tool_uses)},
            }},
        }
    });
}
