#include "arg.h"

#include "build-info.h"
#include "common.h"
#include "log.h"
#include "download.h"
#include "hf-cache.h"

#define JSON_ASSERT GGML_ASSERT
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <mutex>
#include <regex>
#include <unordered_set>
#include <string>
#include <thread>
#include <vector>

#include "http.h"

#ifndef __EMSCRIPTEN__
#ifdef __linux__
#include <linux/limits.h>
#elif defined(_WIN32)
#   if !defined(PATH_MAX)
#   define PATH_MAX MAX_PATH
#   endif
#elif defined(_AIX)
#include <sys/limits.h>
#else
#include <sys/syslimits.h>
#endif
#endif

// isatty
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

using json = nlohmann::ordered_json;

//
// downloader
//

// validate repo name format: owner/repo
static void write_file(const std::string & fname, const std::string & content) {
    const std::string fname_tmp = fname + ".tmp";
    std::ofstream     file(fname_tmp);
    if (!file) {
        throw std::runtime_error(string_format("error: failed to open file '%s'\n", fname.c_str()));
    }

    try {
        file << content;
        file.close();

        // Makes write atomic
        if (rename(fname_tmp.c_str(), fname.c_str()) != 0) {
            LOG_ERR("%s: unable to rename file: %s to %s\n", __func__, fname_tmp.c_str(), fname.c_str());
            // If rename fails, try to delete the temporary file
            if (remove(fname_tmp.c_str()) != 0) {
                LOG_ERR("%s: unable to delete temporary file: %s\n", __func__, fname_tmp.c_str());
            }
        }
    } catch (...) {
        // If anything fails, try to delete the temporary file
        if (remove(fname_tmp.c_str()) != 0) {
            LOG_ERR("%s: unable to delete temporary file: %s\n", __func__, fname_tmp.c_str());
        }

        throw std::runtime_error(string_format("error: failed to write file '%s'\n", fname.c_str()));
    }
}

static void write_etag(const std::string & path, const std::string & etag) {
    const std::string etag_path = path + ".etag";
    write_file(etag_path, etag);
    LOG_DBG("%s: file etag saved: %s\n", __func__, etag_path.c_str());
}

static std::string read_etag(const std::string & path) {
    const std::string etag_path = path + ".etag";
    if (!std::filesystem::exists(etag_path)) {
        return {};
    }
    std::ifstream etag_in(etag_path);
    if (!etag_in) {
        LOG_ERR("%s: could not open .etag file for reading: %s\n", __func__, etag_path.c_str());
        return {};
    }
    std::string etag;
    std::getline(etag_in, etag);
    return etag;
}

static bool is_http_status_ok(int status) {
    return status >= 200 && status < 400;
}

std::pair<std::string, std::string> common_download_split_repo_tag(const std::string & hf_repo_with_tag) {
    auto parts = string_split<std::string>(hf_repo_with_tag, ':');
    std::string tag = parts.size() > 1 ? parts.back() : "";
    std::string hf_repo = parts[0];
    if (string_split<std::string>(hf_repo, '/').size() != 2) {
        throw std::invalid_argument("error: invalid HF repo format, expected <user>/<model>[:quant]\n");
    }
    return {hf_repo, tag};
}

class ProgressBar : public common_download_callback {
    static inline std::mutex mutex;
    static inline std::map<const ProgressBar *, int> lines;
    static inline int max_line = 0;

    std::string filename;
    size_t len = 0;

    static void cleanup(const ProgressBar * line) {
        lines.erase(line);
        if (lines.empty()) {
            max_line = 0;
        }
    }

    static bool is_output_a_tty() {
#if defined(_WIN32)
        return _isatty(_fileno(stdout));
#else
        return isatty(1);
#endif
    }

public:
    ProgressBar() = default;

    void on_start(const common_download_progress & p) override {
        filename = p.url;

        if (auto pos = filename.rfind('/'); pos != std::string::npos) {
            filename = filename.substr(pos + 1);
        }
        if (auto pos = filename.find('?'); pos != std::string::npos) {
            filename = filename.substr(0, pos);
        }
        for (size_t i = 0; i < filename.size(); ++i) {
            if ((filename[i] & 0xC0) != 0x80) {
                if (len++ == 39) {
                    filename.resize(i);
                    filename += "…";
                    break;
                }
            }
        }
    }

    void on_done(const common_download_progress &, bool) override {
        std::lock_guard<std::mutex> lock(mutex);
        cleanup(this);
    }

    void on_update(const common_download_progress & p) override {
        if (!p.total || !is_output_a_tty()) {
            return;
        }

        std::lock_guard<std::mutex> lock(mutex);

        if (lines.find(this) == lines.end()) {
            lines[this] = max_line++;
            std::cout << "\n";
        }
        int lines_up = max_line - lines[this];

        size_t bar = (55 - len) * 2;
        size_t pct = (100 * p.downloaded) / p.total;
        size_t pos = (bar * p.downloaded) / p.total;

        if (lines_up > 0) {
            std::cout << "\033[" << lines_up << "A";
        }
        std::cout << '\r' << "Downloading " << filename << " ";

        for (size_t i = 0; i < bar; i += 2) {
            std::cout << (i + 1 < pos ? "─" : (i < pos ? "╴" : " "));
        }
        std::cout << std::setw(4) << pct << "%\033[K";

        if (lines_up > 0) {
            std::cout << "\033[" << lines_up << "B";
        }
        std::cout << '\r' << std::flush;

        if (p.downloaded == p.total) {
            cleanup(this);
        }
    }

    ProgressBar(const ProgressBar &) = delete;
    ProgressBar & operator=(const ProgressBar &) = delete;
};

static bool common_pull_file(httplib::Client & cli,
                             const std::string & resolve_path,
                             const std::string & path_tmp,
                             bool supports_ranges,
                             common_download_progress & p,
                             common_download_callback * callback) {
    std::ofstream ofs(path_tmp, std::ios::binary | std::ios::app);
    if (!ofs.is_open()) {
        LOG_ERR("%s: error opening local file for writing: %s\n", __func__, path_tmp.c_str());
        return false;
    }

    httplib::Headers headers;
    if (supports_ranges && p.downloaded > 0) {
        headers.emplace("Range", "bytes=" + std::to_string(p.downloaded) + "-");
    }

    const char * func = __func__; // avoid __func__ inside a lambda
    size_t progress_step = 0;

    auto res = cli.Get(resolve_path, headers,
        [&](const httplib::Response &response) {
            if (p.downloaded > 0 && response.status != 206) {
                LOG_WRN("%s: server did not respond with 206 Partial Content for a resume request. Status: %d\n", func, response.status);
                return false;
            }
            if (p.downloaded == 0 && response.status != 200) {
                LOG_WRN("%s: download received non-successful status code: %d\n", func, response.status);
                return false;
            }
            if (p.total == 0 && response.has_header("Content-Length")) {
                try {
                    size_t content_length = std::stoull(response.get_header_value("Content-Length"));
                    p.total = p.downloaded + content_length;
                } catch (const std::exception &e) {
                    LOG_WRN("%s: invalid Content-Length header: %s\n", func, e.what());
                }
            }
            return true;
        },
        [&](const char *data, size_t len) {
            ofs.write(data, len);
            if (!ofs) {
                LOG_ERR("%s: error writing to file: %s\n", func, path_tmp.c_str());
                return false;
            }
            p.downloaded += len;
            progress_step += len;

            if (progress_step >= p.total / 1000 || p.downloaded == p.total) {
                if (callback) {
                    callback->on_update(p);
                    if (callback->is_cancelled()) {
                        return false;
                    }
                }
                progress_step = 0;
            }
            return true;
        },
        nullptr
    );

    if (!res) {
        LOG_ERR("%s: download failed: %s (status: %d)\n",
                __func__,
                httplib::to_string(res.error()).c_str(),
                res ? res->status : -1);
        return false;
    }

    return true;
}

// download one single file from remote URL to local path
// returns status code or -1 on error
static int common_download_file_single_online(const std::string & url,
                                              const std::string & path,
                                              const common_download_opts & opts,
                                              bool skip_etag) {
    static const int max_attempts        = 3;
    static const int retry_delay_seconds = 2;

    const bool file_exists = std::filesystem::exists(path);

    if (file_exists && skip_etag) {
        LOG_DBG("%s: using cached file: %s\n", __func__, path.c_str());
        return 304; // 304 Not Modified - fake cached response
    }

    auto [cli, parts] = common_http_client(url);

    httplib::Headers headers;
    for (const auto & h : opts.headers) {
        headers.emplace(h.first, h.second);
    }
    if (headers.find("User-Agent") == headers.end()) {
        headers.emplace("User-Agent", "inferssd/" + std::string(llama_build_info()));
    }
    if (!opts.bearer_token.empty()) {
        headers.emplace("Authorization", "Bearer " + opts.bearer_token);
    }
    cli.set_default_headers(headers);

    std::string last_etag;
    if (file_exists) {
        last_etag = read_etag(path);
    } else {
        LOG_DBG("%s: no previous model file found %s\n", __func__, path.c_str());
    }

    auto head = cli.Head(parts.path);
    if (!head || head->status < 200 || head->status >= 300) {
        LOG_WRN("%s: HEAD failed, status: %d\n", __func__, head ? head->status : -1);
        if (file_exists) {
            LOG_INF("%s: using cached file (HEAD failed): %s\n", __func__, path.c_str());
            return 304; // 304 Not Modified - fake cached response
        }
        return head ? head->status : -1;
    }

    std::string etag;
    if (head->has_header("ETag")) {
        etag = head->get_header_value("ETag");
    }

    common_download_progress p;
    p.url = url;
    if (head->has_header("Content-Length")) {
        try {
            p.total = std::stoull(head->get_header_value("Content-Length"));
        } catch (const std::exception& e) {
            LOG_WRN("%s: invalid Content-Length in HEAD response: %s\n", __func__, e.what());
        }
    }

    bool supports_ranges = false;
    if (head->has_header("Accept-Ranges")) {
        supports_ranges = head->get_header_value("Accept-Ranges") != "none";
    }

    if (file_exists) {
        if (etag.empty()) {
            LOG_DBG("%s: using cached file (no server etag): %s\n", __func__, path.c_str());
            return 304; // 304 Not Modified - fake cached response
        }
        if (!last_etag.empty() && last_etag == etag) {
            LOG_DBG("%s: using cached file (same etag): %s\n", __func__, path.c_str());
            return 304; // 304 Not Modified - fake cached response
        }
        if (remove(path.c_str()) != 0) {
            LOG_ERR("%s: unable to delete file: %s\n", __func__, path.c_str());
            return -1;
        }
    }

    { // silent
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    }

    bool success = false;
    const std::string path_temporary = path + ".downloadInProgress";
    int delay = retry_delay_seconds;

    if (opts.callback) {
        opts.callback->on_start(p);
    }

    for (int i = 0; i < max_attempts; ++i) {
        if (opts.callback && opts.callback->is_cancelled()) {
            break;
        }
        if (i) {
            LOG_WRN("%s: retrying after %d seconds...\n", __func__, delay);
            std::this_thread::sleep_for(std::chrono::seconds(delay));
            delay *= retry_delay_seconds;
        }

        size_t existing_size = 0;

        if (std::filesystem::exists(path_temporary)) {
            if (supports_ranges) {
                existing_size = std::filesystem::file_size(path_temporary);
            } else if (remove(path_temporary.c_str()) != 0) {
                LOG_ERR("%s: unable to delete file: %s\n", __func__, path_temporary.c_str());
                break;
            }
        }

        p.downloaded = existing_size;

        LOG_DBG("%s: downloading from %s to %s (etag:%s)...\n",
                __func__, common_http_show_masked_url(parts).c_str(),
                path_temporary.c_str(), etag.c_str());

        if (common_pull_file(cli, parts.path, path_temporary, supports_ranges, p, opts.callback)) {
            if (std::rename(path_temporary.c_str(), path.c_str()) != 0) {
                LOG_ERR("%s: unable to rename file: %s to %s\n", __func__, path_temporary.c_str(), path.c_str());
                break;
            }
            if (!etag.empty() && !skip_etag) {
                write_etag(path, etag);
            }
            success = true;
            break;
        }
    }

    if (opts.callback) {
        opts.callback->on_done(p, success);
    }
    if (opts.callback && opts.callback->is_cancelled() &&
        std::filesystem::exists(path_temporary)) {
        if (remove(path_temporary.c_str()) != 0) {
            LOG_ERR("%s: unable to delete temporary file: %s\n", __func__, path_temporary.c_str());
        }
    }
    if (!success) {
        LOG_ERR("%s: download failed after %d attempts\n", __func__, max_attempts);
        return -1; // max attempts reached
    }

    return head->status;
}

std::pair<long, std::vector<char>> common_remote_get_content(const std::string          & url,
                                                             const common_remote_params & params) {
    auto [cli, parts] = common_http_client(url);

    httplib::Headers headers;
    for (const auto & h : params.headers) {
        headers.emplace(h.first, h.second);
    }
    if (headers.find("User-Agent") == headers.end()) {
        headers.emplace("User-Agent", "inferssd/" + std::string(llama_build_info()));
    }

    if (params.timeout > 0) {
        cli.set_read_timeout(params.timeout, 0);
        cli.set_write_timeout(params.timeout, 0);
    }

    std::vector<char> buf;
    auto res = cli.Get(parts.path, headers,
        [&](const char *data, size_t len) {
            buf.insert(buf.end(), data, data + len);
            return params.max_size == 0 ||
                   buf.size() <= static_cast<size_t>(params.max_size);
        },
        nullptr
    );

    if (!res) {
        throw std::runtime_error("error: cannot make GET request");
    }

    return { res->status, std::move(buf) };
}

int common_download_file_single(const std::string & url,
                                const std::string & path,
                                const common_download_opts & opts,
                                bool skip_etag) {
    if (!opts.offline) {
        ProgressBar tty_cb;
        common_download_opts online_opts = opts;
        if (!online_opts.callback) {
            online_opts.callback = &tty_cb;
        }
        return common_download_file_single_online(url, path, online_opts, skip_etag);
    }

    if (!std::filesystem::exists(path)) {
        LOG_ERR("%s: required file is not available in cache (offline mode): %s\n", __func__, path.c_str());
        return -1;
    }

    LOG_DBG("%s: using cached file (offline mode): %s\n", __func__, path.c_str());

    // notify the callback that the file was cached
    if (opts.callback) {
        common_download_progress p;
        p.url = url;
        p.cached = true;
        opts.callback->on_start(p);
        opts.callback->on_done(p, true);
    }

    return 304; // Not Modified - fake cached response
}

struct gguf_split_info {
    std::string prefix; // tag included
    std::string tag;
    int index;
    int count;
};

static gguf_split_info get_gguf_split_info(const std::string & path) {
    static const std::regex re_split("^(.+)-([0-9]{5})-of-([0-9]{5})$", std::regex::icase);
    static const std::regex re_tag("[-.]([A-Z0-9_]+)$", std::regex::icase);
    std::smatch m;

    std::string prefix = path;
    if (!string_remove_suffix(prefix, ".gguf")) {
        return {};
    }

    int index = 1;
    int count = 1;

    if (std::regex_match(prefix, m, re_split)) {
        index = std::stoi(m[2].str());
        count = std::stoi(m[3].str());
        prefix = m[1].str();
    }

    std::string tag;
    if (std::regex_search(prefix, m, re_tag)) {
        tag = m[1].str();
        for (char & c : tag) {
            c = std::toupper((unsigned char)c);
        }
    }

    return {std::move(prefix), std::move(tag), index, count};
}

// Q4_0 -> 4, F16 -> 16, NVFP4 -> 4, Q8_K_M -> 8, etc
static int extract_quant_bits(const std::string & filename) {
    auto split = get_gguf_split_info(filename);

    auto pos = split.tag.find_first_of("0123456789");
    if (pos == std::string::npos) {
        return 0;
    }

    return std::stoi(split.tag.substr(pos));
}

static hf_cache::hf_files get_split_files(const hf_cache::hf_files & files,
                                          const hf_cache::hf_file  & file) {
    auto split = get_gguf_split_info(file.path);

    if (split.index < 1 || split.index > split.count) {
        return {};
    }
    if (split.count <= 1) {
        return {file};
    }
    hf_cache::hf_files result;

    for (const auto & f : files) {
        auto split_f = get_gguf_split_info(f.path);
        if (split_f.count == split.count && split_f.prefix == split.prefix) {
            result.push_back(f);
        }
    }
    std::sort(result.begin(), result.end(), [](const auto & a, const auto & b) {
        return a.path < b.path;
    });
    if (result.size() != static_cast<size_t>(split.count)) {
        return {};
    }
    for (int i = 0; i < split.count; ++i) {
        if (get_gguf_split_info(result[i].path).index != i + 1) {
            return {};
        }
    }
    return result;
}

static std::string gguf_lower(std::string s) {
    for (auto & c : s) {
        c = char(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

static std::string gguf_basename_lower(const std::string & path) {
    const auto slash = path.rfind('/');
    return gguf_lower(path.substr(slash == std::string::npos ? 0 : slash + 1));
}

static std::string gguf_parent_dir_lower(const std::string & path) {
    const auto slash = path.rfind('/');
    if (slash == std::string::npos || slash == 0) {
        return {};
    }
    const auto prev = path.rfind('/', slash - 1);
    const size_t start = prev == std::string::npos ? 0 : prev + 1;
    return gguf_lower(path.substr(start, slash - start));
}

static bool gguf_has_delimited_token(const std::string & lower_name, const std::string & token) {
    size_t pos = 0;
    while ((pos = lower_name.find(token, pos)) != std::string::npos) {
        const bool left_ok = pos == 0 ||
            lower_name[pos - 1] == '-' || lower_name[pos - 1] == '_' || lower_name[pos - 1] == '.';
        const size_t end = pos + token.size();
        const bool right_ok = end == lower_name.size() ||
            lower_name[end] == '-' || lower_name[end] == '_' || lower_name[end] == '.';
        if (left_ok && right_ok) {
            return true;
        }
        ++pos;
    }
    return false;
}

static bool gguf_is_single_quant_token(const std::string & token) {
    static const std::regex re_single("^(f16|f32|f64|bf16|fp8|fp16|fp32|mxfp4|nvfp4|q[1-8])$");
    return std::regex_match(token, re_single);
}

static bool gguf_is_size_token(const std::string & token) {
    static const std::regex re_size("^[0-9]+b$");
    return std::regex_match(token, re_size);
}

// Consumes one bounded GGUF quantization/precision token sequence starting at raw[i]
// (for example: q4 + 0, q4 + k + m, iq4 + xs, tq1 + 0, f16, bf16, mxfp4) without
// swallowing subsequent model-variant tokens such as _it or _pt.
static size_t gguf_quant_token_span(const std::vector<std::string> & raw, size_t i) {
    const std::string & t0 = raw[i];
    const size_t rem = raw.size() - i;
    if (t0.size() == 2 && t0[0] == 'q' && t0[1] >= '1' && t0[1] <= '8') {
        if (rem >= 4 && (raw[i + 1] == "0" || raw[i + 1] == "1") &&
                (raw[i + 2] == "4" || raw[i + 2] == "8") &&
                (raw[i + 3] == "4" || raw[i + 3] == "8")) {
            return 4;
        }
        if (rem >= 3 && raw[i + 1] == "k" &&
                (raw[i + 2] == "xxs" || raw[i + 2] == "xs" || raw[i + 2] == "s" ||
                 raw[i + 2] == "m" || raw[i + 2] == "l" || raw[i + 2] == "xl")) {
            return 3;
        }
        if (rem >= 3 && (raw[i + 1] == "0" || raw[i + 1] == "1") &&
                (raw[i + 2] == "r4" || raw[i + 2] == "r8")) {
            return 3;
        }
        if (rem >= 2 && (raw[i + 1] == "0" || raw[i + 1] == "1" || raw[i + 1] == "k" ||
                         raw[i + 1] == "nl" || raw[i + 1] == "xxs" || raw[i + 1] == "xs" ||
                         raw[i + 1] == "s" || raw[i + 1] == "m" || raw[i + 1] == "l" ||
                         raw[i + 1] == "xl")) {
            return 2;
        }
        return 1;
    }
    if (t0.size() == 3 && t0[0] == 'i' && t0[1] == 'q' && t0[2] >= '1' && t0[2] <= '4') {
        if (rem >= 3 && (raw[i + 1] == "nl" || raw[i + 1] == "xs" || raw[i + 1] == "xxs" ||
                         raw[i + 1] == "s" || raw[i + 1] == "m" || raw[i + 1] == "bn") &&
                (raw[i + 2] == "r4" || raw[i + 2] == "r8")) {
            return 3;
        }
        if (rem >= 2 && (raw[i + 1] == "xxs" || raw[i + 1] == "xs" || raw[i + 1] == "s" ||
                         raw[i + 1] == "m" || raw[i + 1] == "nl" || raw[i + 1] == "bn")) {
            return 2;
        }
        return 1;
    }
    if (t0.size() == 3 && t0[0] == 't' && t0[1] == 'q' && (t0[2] == '1' || t0[2] == '2')) {
        if (rem >= 2 && raw[i + 1] == "0") {
            return 2;
        }
        return 1;
    }
    if (gguf_is_single_quant_token(t0)) {
        return 1;
    }
    return 0;
}

static std::vector<std::string> gguf_family_tokens(const std::string & path, bool projector) {
    const auto split = get_gguf_split_info(path);
    const std::string name = gguf_basename_lower(split.prefix);

    std::vector<std::string> raw;
    size_t pos = 0;
    while (pos < name.size()) {
        size_t end = name.find_first_of("-_.", pos);
        if (end == std::string::npos) {
            end = name.size();
        }
        if (end > pos) {
            raw.push_back(name.substr(pos, end - pos));
        }
        pos = end + 1;
    }

    const bool in_vision_dir = projector && gguf_parent_dir_lower(path) == "vision";
    std::vector<std::string> tokens;
    for (size_t i = 0; i < raw.size(); ) {
        if (projector && raw[i] == "mmproj") {
            ++i;
            // Preserve the ggml-org/LLaVA "mmproj-model-<quant>" marker convention
            // while retaining any model family tokens before or after it.
            if (i < raw.size() && raw[i] == "model") {
                ++i;
            }
            continue;
        }
        if (in_vision_dir && raw[i] == "vision") {
            ++i;
            continue;
        }
        if (const size_t qspan = gguf_quant_token_span(raw, i); qspan > 0) {
            i += qspan;
            continue;
        }
        tokens.push_back(raw[i]);
        ++i;
    }
    return tokens;
}

// Match rank between a model's family tokens and a projector's family tokens:
//   0 = incompatible (projector names a different model family or variant)
//   1 = generic repo-scoped projector (no model family in its name, e.g. mmproj-F16.gguf, mmproj-model-f16.gguf)
//   2 = prefixed base-model suffix match (adapter/modality prefix followed by >=2 tokens matching model's family prefix,
//       e.g. mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf for Llama-3.2-1B-Instruct-Q8_0.gguf)
//   3 = family prefix match (projector names the base family of a variant, e.g. Qwen3.5-4B-mmproj-F16 for Qwen3.5-4B.i1-Q4_K_M)
//   4 = exact family match
static int gguf_mmproj_family_rank(const std::vector<std::string> & model_tokens,
                                   const std::vector<std::string> & proj_tokens) {
    if (proj_tokens.empty()) {
        return 1;
    }
    if (model_tokens.empty()) {
        return 0;
    }
    if (proj_tokens.size() <= model_tokens.size() &&
            std::equal(proj_tokens.begin(), proj_tokens.end(), model_tokens.begin())) {
        return proj_tokens.size() == model_tokens.size() ? 4 : 3;
    }
    // Account for adapter/modality-prefixed projectors that name their base model at the end
    // (e.g. mmproj-ultravox-v0_5-llama-3_2-1b -> ["ultravox","v0","5","llama","3","2","1b"]).
    for (size_t k = 1; k + 2 <= proj_tokens.size(); ++k) {
        const size_t suffix_len = proj_tokens.size() - k;
        if (suffix_len > model_tokens.size()) {
            continue;
        }
        bool prefix_has_size = false;
        for (size_t j = 0; j < k; ++j) {
            if (gguf_is_size_token(proj_tokens[j])) {
                prefix_has_size = true;
                break;
            }
        }
        if (prefix_has_size) {
            break;
        }
        if (std::equal(proj_tokens.begin() + k, proj_tokens.end(), model_tokens.begin())) {
            return 2;
        }
    }
    return 0;
}

static common_hf_file_role gguf_filename_role(const std::string & path);

static hf_cache::hf_file find_best_mmproj(const hf_cache::hf_files & files,
                                          const std::string        & model) {
    hf_cache::hf_file best;
    int best_rank = 0;
    size_t best_depth = 0;
    int best_diff = 0;
    bool found = false;

    auto model_bits = extract_quant_bits(model);
    const auto model_tokens = gguf_family_tokens(model, false);
    auto model_parts = string_split<std::string>(model, '/');
    auto model_dir = model_parts.end() - 1;

    for (const auto & f : files) {
        if (!string_ends_with(f.path, ".gguf") ||
            gguf_filename_role(f.path) != common_hf_file_role::projector) {
            continue;
        }

        auto mmproj_parts = string_split<std::string>(f.path, '/');
        auto mmproj_dir = mmproj_parts.end() - 1;

        auto [_, dir] = std::mismatch(model_parts.begin(), model_dir,
                                      mmproj_parts.begin(), mmproj_dir);
        if (dir != mmproj_dir) {
            if (dir + 1 != mmproj_dir || gguf_lower(*dir) != "vision") {
                continue;
            }
        }

        const int rank = gguf_mmproj_family_rank(model_tokens, gguf_family_tokens(f.path, true));
        if (rank == 0) {
            continue;
        }

        size_t depth = dir - mmproj_parts.begin();
        auto bits = extract_quant_bits(f.path);
        auto diff = std::abs(bits - model_bits);

        if (!found || rank > best_rank ||
                (rank == best_rank && (depth > best_depth || (depth == best_depth && diff < best_diff)))) {
            best = f;
            best_rank = rank;
            best_depth = depth;
            best_diff = diff;
            found = true;
        }
    }
    return best;
}

static bool gguf_filename_is_model(const std::string & filepath) {
    if (!string_ends_with(filepath, ".gguf")) {
        return false;
    }

    const auto filename = gguf_basename_lower(filepath);
    return filename.find("mmproj")  == std::string::npos &&
           filename.find("imatrix") == std::string::npos;
}

static common_hf_file_role gguf_filename_role(const std::string & path) {
    const auto filename = gguf_basename_lower(path);
    const auto parent_dir = gguf_parent_dir_lower(path);
    const auto stem = string_ends_with(filename, ".gguf")
        ? filename.substr(0, filename.size() - 5)
        : filename;
    if (filename.find("mmproj") != std::string::npos ||
            (parent_dir == "vision" && gguf_has_delimited_token(stem, "vision"))) {
        return common_hf_file_role::projector;
    }
    if (string_starts_with(filename, "vocoder-") || string_starts_with(filename, "wavtokenizer-")) {
        return common_hf_file_role::vocoder;
    }
    const auto parts = string_split<std::string>(path, '/');
    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        const auto dir = gguf_lower(parts[i]);
        if (dir == "token2wav" || dir == "token2wav-gguf") {
            return common_hf_file_role::vocoder;
        }
    }
    if (string_starts_with(filename, "engram-") || string_starts_with(filename, "ple-") ||
            string_starts_with(filename, "lora-") ||
            parent_dir == "tts" ||
            (parent_dir == "audio" && (gguf_has_delimited_token(stem, "audio") ||
                                       gguf_has_delimited_token(stem, "whisper") ||
                                       gguf_has_delimited_token(stem, "projector")))) {
        return common_hf_file_role::attachment;
    }
    if (string_starts_with(filename, "mtp-") || string_starts_with(filename, "draft-") ||
            (string_starts_with(filename, "gemma-4-") && filename.find("-assistant-") != std::string::npos)) {
        return common_hf_file_role::draft;
    }
    for (const char * role : {"dspark", "dflash", "dflash2", "lilicorr", "eagle3"}) {
        const std::string prefix = std::string(role) + "-";
        if (string_starts_with(filename, prefix) || filename.find("-" + prefix) != std::string::npos) {
            return common_hf_file_role::draft;
        }
    }
    return common_hf_file_role::model;
}

static hf_cache::hf_files complete_shard_set(const hf_cache::hf_files & files, const hf_cache::hf_file & file) {
    auto shards = get_split_files(files, file);
    if (shards.empty()) {
        throw std::invalid_argument("incomplete GGUF shard set for '" + file.path + "'");
    }
    return shards;
}

static std::regex gguf_quant_pattern(const std::string & tag) {
    return std::regex("(^|[-._])" + regex_escape(tag) + "(?=[-.]|$)", std::regex::icase);
}

static hf_cache::hf_files find_best_model(const hf_cache::hf_files & files, const std::string & tag,
                                          common_hf_file_role role, bool require_unique) {
    const auto has_role = [&](const auto & f) {
        return string_ends_with(f.path, ".gguf") &&
                (role == common_hf_file_role::projector || gguf_filename_is_model(f.path)) &&
                gguf_filename_role(f.path) == role;
    };
    if (require_unique) {
        if (tag.empty()) {
            throw std::invalid_argument("unique GGUF selection requires a quantization");
        }
        const std::regex pattern = gguf_quant_pattern(tag);
        hf_cache::hf_files matches;
        for (const auto & f : files) {
            if (has_role(f) && std::regex_search(gguf_basename_lower(f.path), pattern)) {
                matches.push_back(f);
            }
        }
        if (matches.empty()) {
            return {};
        }
        // Every matching file must belong to the same complete shard set.
        auto shards = get_split_files(matches, matches.front());
        if (shards.size() != matches.size()) {
            throw std::invalid_argument("incomplete or ambiguous GGUF selection; expected one complete shard set");
        }
        return shards;
    }
    const bool named_role = std::any_of(files.begin(), files.end(), has_role);
    const auto is_generic_artifact = [](const hf_cache::hf_file & f) {
        return string_ends_with(f.path, ".gguf") &&
                gguf_filename_is_model(f.path) &&
                gguf_filename_role(f.path) == common_hf_file_role::model;
    };
    const auto eligible = [&](const hf_cache::hf_file & f) {
        if (has_role(f)) {
            return true;
        }
        // Standalone companion repositories may omit a role prefix, but never fall back to an
        // incompatible artifact role (for example, an adapter or draft when selecting a model).
        return !named_role && role != common_hf_file_role::model && is_generic_artifact(f);
    };
    std::vector<std::string> tags;

    if (!tag.empty()) {
        tags.push_back(tag);
    } else {
        tags = {"Q4_K_M", "Q8_0"};
    }

    for (const auto & t : tags) {
        const std::regex pattern = gguf_quant_pattern(t);
        for (const auto & f : files) {
            if (eligible(f) && std::regex_search(gguf_basename_lower(f.path), pattern)) {
                auto split = get_gguf_split_info(f.path);
                if (split.count > 1 && split.index != 1) {
                    continue;
                }
                return complete_shard_set(files, f);
            }
        }
    }

    // fallback to first available model only if tag is empty
    if (tag.empty()) {
        for (const auto & f : files) {
            if (eligible(f)) {
                auto split = get_gguf_split_info(f.path);
                if (split.count > 1 && split.index != 1) {
                    continue;
                }
                return complete_shard_set(files, f);
            }
        }
    }

    return {};
}

static void list_available_gguf_files(const hf_cache::hf_files & files) {
    LOG_INF("Available GGUF files:\n");
    for (const auto & f : files) {
        if (string_ends_with(f.path, ".gguf")) {
            LOG_INF(" - %s\n", f.path.c_str());
        }
    }
}

struct hf_plan {
    hf_cache::hf_files model_files;
    hf_cache::hf_files projector_files;
};

// Both the native downloader and the typed launcher plan from one listing.
static hf_plan plan_hf_files(const hf_cache::hf_files & all,
                             const std::string & tag,
                             const std::string & requested,
                             bool download_mmproj,
                             common_hf_file_role role,
                             bool require_unique = false) {
    hf_plan plan;

    if (requested.empty()) {
        plan.model_files = find_best_model(all, tag, role, require_unique);
        if (plan.model_files.empty()) {
            throw std::invalid_argument("no " + (tag.empty() ? "" : tag + " ") + "GGUF files found in repository");
        }
    } else {
        auto exact = std::find_if(all.begin(), all.end(), [&](const auto & file) {
            return file.path == requested && string_ends_with(file.path, ".gguf");
        });
        if (exact == all.end()) {
            throw std::invalid_argument("GGUF file '" + requested + "' not found in repository");
        }
        plan.model_files = complete_shard_set(all, *exact);
    }

    if (download_mmproj && role == common_hf_file_role::model) {
        auto projector = find_best_mmproj(all, plan.model_files.front().path);
        if (!projector.path.empty()) {
            plan.projector_files = complete_shard_set(all, projector);
        }
    }
    return plan;
}

struct hf_option {
    std::string quant; // selects exactly model_files as the plan's quant with require_unique; empty when none does
    hf_cache::hf_files model_files;
    hf_cache::hf_files projector_files;
};

static bool hf_quant_selects(const hf_cache::hf_files & all, const std::string & quant, const hf_cache::hf_files & files) {
    try {
        const auto found = find_best_model(all, quant, common_hf_file_role::model, true);
        return std::equal(found.begin(), found.end(), files.begin(), files.end(),
            [](const auto & a, const auto & b) { return a.path == b.path; });
    } catch (const std::invalid_argument &) {
        return false;
    }
}

// The tags `-hf REPO:TAG` takes, in the launcher as in the server: a letter or digit, then letters, digits, '_', '.', '-'.
static bool hf_tag_syntax(const std::string & tag) {
    static const std::regex syntax("^[A-Za-z0-9][A-Za-z0-9_.-]*$");
    return std::regex_match(tag, syntax);
}

// Every complete set of main weights in a listing (one file, or every shard of one split), in listing order, each
// with the projector the plan pairs with it, or none where that projector is a split with a shard missing (a download
// of it, which completes every set it fetches, refuses it). Drafts, adapters, projectors and other companion roles are
// no option. An option's quant is what its name adds to the name every option shares ("UD-Q4_K_XL" from
// "Model-UD-Q4_K_XL" beside "Model-Q8_0"), or the quantization at its end when it is the only option, taken
// further left a part at a time until it selects that set alone; empty when no such tag has the `-hf` form.
static std::vector<hf_option> list_hf_options(const hf_cache::hf_files & all) {
    std::vector<hf_option> options;
    std::vector<std::string> names;
    for (const auto & f : all) {
        if (!gguf_filename_is_model(f.path) || gguf_filename_role(f.path) != common_hf_file_role::model) {
            continue;
        }
        const auto split = get_gguf_split_info(f.path);
        if ((split.count > 1 && split.index != 1) || get_split_files(all, f).empty()) {
            continue;
        }
        auto model_files = get_split_files(all, f);
        const auto projector = find_best_mmproj(all, model_files.front().path);
        auto projector_files = projector.path.empty() ? hf_cache::hf_files{} : get_split_files(all, projector);
        options.push_back({"", std::move(model_files), std::move(projector_files)});
        const auto slash = split.prefix.rfind('/');
        names.push_back(split.prefix.substr(slash == std::string::npos ? 0 : slash + 1));
    }
    // A label starts at the start of the name or just after a '-' or '.'.
    const auto part_start = [](const std::string & name, size_t end) {
        const auto cut = end == 0 ? std::string::npos : name.find_last_of("-.", end - 1);
        return cut == std::string::npos ? size_t(0) : cut + 1;
    };
    size_t shared = 0;
    if (names.size() > 1) {
        shared = names[0].size();
        for (const auto & name : names) {
            shared = std::mismatch(names[0].begin(), names[0].begin() + std::min(shared, name.size()), name.begin()).first
                - names[0].begin();
        }
        shared = part_start(names[0], shared);
    }
    for (size_t i = 0; i < options.size(); ++i) {
        const auto & name = names[i];
        size_t start = shared;
        if (names.size() == 1) {
            const auto tag = get_gguf_split_info(options[i].model_files.front().path).tag;
            start = tag.size() < name.size() ? name.size() - tag.size() : 0;
        }
        if (start >= name.size()) {
            start = 0;
        }
        for (;;) {
            const auto quant = name.substr(start);
            if (hf_tag_syntax(quant) && hf_quant_selects(all, quant, options[i].model_files)) {
                options[i].quant = quant;
                break;
            }
            if (start == 0) {
                break;
            }
            start = part_start(name, start - 1);
        }
    }
    return options;
}

// Every complete draft-role set in a listing (MTP heads, draft models, DFlash and the like), one GGUF or every shard
// of one split, in listing order. Which of them a launch drafts with is the launch's to decide.
static std::vector<hf_cache::hf_files> list_hf_drafts(const hf_cache::hf_files & all) {
    std::vector<hf_cache::hf_files> drafts;
    for (const auto & f : all) {
        if (!gguf_filename_is_model(f.path) || gguf_filename_role(f.path) != common_hf_file_role::draft) {
            continue;
        }
        const auto split = get_gguf_split_info(f.path);
        if (split.count > 1 && split.index != 1) {
            continue;
        }
        auto shards = get_split_files(all, f);
        if (!shards.empty()) {
            drafts.push_back(std::move(shards));
        }
    }
    return drafts;
}

static hf_plan get_hf_plan(const common_params_model & model,
                           const common_download_opts & opts,
                           bool download_mmproj) {
    auto [repo, tag] = common_download_split_repo_tag(model.hf_repo);
    hf_cache::hf_files all;
    if (!opts.offline) {
        all = hf_cache::get_repo_files(repo, opts.bearer_token);
    }
    if (all.empty()) {
        all = hf_cache::get_cached_files(repo);
    }
    try {
        return plan_hf_files(all, tag, model.hf_file, download_mmproj, opts.hf_role);
    } catch (const std::invalid_argument & error) {
        LOG_ERR("%s: %s (%s)\n", __func__, error.what(), repo.c_str());
        list_available_gguf_files(all);
        return {};
    }
}

bool common_print_hf_plan() {
    try {
        const auto input = json::parse(std::cin);
        hf_cache::hf_files files;
        for (auto & name : input.at("files").get<std::vector<std::string>>()) {
            files.emplace_back().path = std::move(name);
        }
        const auto role = input.value("role", std::string("model"));
        const std::map<std::string, common_hf_file_role> roles{
            {"model", common_hf_file_role::model}, {"projector", common_hf_file_role::projector},
            {"draft", common_hf_file_role::draft}, {"vocoder", common_hf_file_role::vocoder},
        };
        if (!roles.count(role)) {
            throw std::invalid_argument("invalid GGUF artifact role");
        }
        const auto plan = plan_hf_files(files, input.at("quant").get<std::string>(),
            input.at("filename").get<std::string>(), input.at("auto_projector").get<bool>(), roles.at(role),
            input.value("require_unique", false));
        const auto paths = [](const hf_cache::hf_files & entries) {
            std::vector<std::string> result;
            for (const auto & entry : entries) {
                result.push_back(entry.path);
            }
            return result;
        };
        std::cout << json{{"model", paths(plan.model_files)}, {"projector", paths(plan.projector_files)}}.dump(-1, ' ', true) << '\n';
        return true;
    } catch (const std::exception & error) {
        fprintf(stderr, "error: %s\n", error.what());
        return false;
    }
}

bool common_print_hf_options() {
    try {
        const auto input = json::parse(std::cin);
        hf_cache::hf_files files;
        for (auto & name : input.at("files").get<std::vector<std::string>>()) {
            files.emplace_back().path = std::move(name);
        }
        const auto paths = [](const hf_cache::hf_files & entries) {
            std::vector<std::string> result;
            for (const auto & entry : entries) {
                result.push_back(entry.path);
            }
            return result;
        };
        auto options = json::array();
        for (const auto & option : list_hf_options(files)) {
            options.push_back({{"quant", option.quant}, {"model", paths(option.model_files)},
                {"projector", paths(option.projector_files)}});
        }
        auto drafts = json::array();
        for (const auto & draft : list_hf_drafts(files)) {
            drafts.push_back({{"files", paths(draft)}});
        }
        std::cout << json{{"options", options}, {"drafts", drafts}}.dump(-1, ' ', true) << '\n';
        return true;
    } catch (const std::exception & error) {
        fprintf(stderr, "error: %s\n", error.what());
        return false;
    }
}

struct download_task {
    std::string url;
    std::string path;
};

static std::vector<download_task> get_url_tasks(const common_params_model & model) {
    auto split = get_gguf_split_info(model.url);

    if (split.count <= 1) {
        return {{model.url, model.path}};
    }

    auto filename = split.prefix;
    if (auto pos = split.prefix.rfind('/'); pos != std::string::npos) {
        filename = split.prefix.substr(pos + 1);
    }

    auto parent_path = std::filesystem::path(model.path).parent_path();
    auto prefix_path = (parent_path / filename).string();

    std::vector<download_task> tasks;
    for (int i = 1; i <= split.count; i++) {
        auto suffix = string_format("-%05d-of-%05d.gguf", i, split.count);
        tasks.push_back({split.prefix + suffix, prefix_path + suffix});
    }
    return tasks;
}

common_download_model_result common_download_model(const common_params_model  & model,
                                                   const common_download_opts & opts,
                                                   bool download_mmproj) {
    common_download_model_result result;
    std::vector<download_task> tasks;
    hf_plan hf;

    bool is_hf = !model.hf_repo.empty();

    if (is_hf) {
        hf = get_hf_plan(model, opts, download_mmproj);
        for (const auto & f : hf.model_files) {
            tasks.push_back({f.url, f.local_path});
        }
        for (const auto & f : hf.projector_files) {
            tasks.push_back({f.url, f.local_path});
        }
    } else if (!model.url.empty()) {
        tasks = get_url_tasks(model);
    } else {
        result.model_path = model.path;
        return result;
    }

    if (tasks.empty()) {
        return result;
    }

    std::vector<std::future<bool>> futures;
    for (const auto & task : tasks) {
        futures.push_back(std::async(std::launch::async,
            [&task, &opts, is_hf]() {
                int status = common_download_file_single(task.url, task.path, opts, is_hf);
                return is_http_status_ok(status);
            }
        ));
    }

    for (auto & f : futures) {
        if (!f.get()) {
            return {};
        }
    }

    if (is_hf) {
        for (const auto & f : hf.model_files) {
            hf_cache::finalize_file(f);
        }
        result.model_path = hf.model_files.front().final_path;
        for (const auto & f : hf.projector_files) {
            hf_cache::finalize_file(f);
        }
        if (!hf.projector_files.empty()) {
            result.mmproj_path = hf.projector_files.front().final_path;
        }
    } else {
        result.model_path = model.path;
    }

    return result;
}

//
// Docker registry functions
//

static std::string common_docker_get_token(const std::string & repo) {
    std::string url = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:" + repo + ":pull";

    common_remote_params params;
    auto                 res = common_remote_get_content(url, params);

    if (res.first != 200) {
        throw std::runtime_error("Failed to get Docker registry token, HTTP code: " + std::to_string(res.first));
    }

    std::string            response_str(res.second.begin(), res.second.end());
    nlohmann::ordered_json response = nlohmann::ordered_json::parse(response_str);

    if (!response.contains("token")) {
        throw std::runtime_error("Docker registry token response missing 'token' field");
    }

    return response["token"].get<std::string>();
}

std::string common_docker_resolve_model(const std::string & docker) {
    // Parse ai/smollm2:135M-Q4_0
    size_t      colon_pos = docker.find(':');
    std::string repo, tag;
    if (colon_pos != std::string::npos) {
        repo = docker.substr(0, colon_pos);
        tag  = docker.substr(colon_pos + 1);
    } else {
        repo = docker;
        tag  = "latest";
    }

    // ai/ is the default
    size_t      slash_pos = docker.find('/');
    if (slash_pos == std::string::npos) {
        repo.insert(0, "ai/");
    }

    LOG_INF("%s: Downloading Docker Model: %s:%s\n", __func__, repo.c_str(), tag.c_str());
    try {
        // --- helper: digest validation ---
        auto validate_oci_digest = [](const std::string & digest) -> std::string {
            // Expected: algo:hex ; start with sha256 (64 hex chars)
            // You can extend this map if supporting other algorithms in future.
            static const std::regex re("^sha256:([a-fA-F0-9]{64})$");
            std::smatch m;
            if (!std::regex_match(digest, m, re)) {
                throw std::runtime_error("Invalid OCI digest format received in manifest: " + digest);
            }
            // normalize hex to lowercase
            std::string normalized = digest;
            std::transform(normalized.begin()+7, normalized.end(), normalized.begin()+7, [](unsigned char c){
                return std::tolower(c);
            });
            return normalized;
        };

        std::string token = common_docker_get_token(repo);  // Get authentication token

        // Get manifest
        // TODO: cache the manifest response so that it appears in the model list
        const std::string    url_prefix = "https://registry-1.docker.io/v2/" + repo;
        std::string          manifest_url = url_prefix + "/manifests/" + tag;
        common_remote_params manifest_params;
        manifest_params.headers.push_back({"Authorization", "Bearer " + token});
        manifest_params.headers.push_back({"Accept",
            "application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json"
        });
        auto manifest_res = common_remote_get_content(manifest_url, manifest_params);
        if (manifest_res.first != 200) {
            throw std::runtime_error("Failed to get Docker manifest, HTTP code: " + std::to_string(manifest_res.first));
        }

        std::string            manifest_str(manifest_res.second.begin(), manifest_res.second.end());
        nlohmann::ordered_json manifest = nlohmann::ordered_json::parse(manifest_str);
        std::string            gguf_digest;  // Find the GGUF layer
        if (manifest.contains("layers")) {
            for (const auto & layer : manifest["layers"]) {
                if (layer.contains("mediaType")) {
                    std::string media_type = layer["mediaType"].get<std::string>();
                    if (media_type == "application/vnd.docker.ai.gguf.v3" ||
                        media_type.find("gguf") != std::string::npos) {
                        gguf_digest = layer["digest"].get<std::string>();
                        break;
                    }
                }
            }
        }

        if (gguf_digest.empty()) {
            throw std::runtime_error("No GGUF layer found in Docker manifest");
        }

        // Validate & normalize digest
        gguf_digest = validate_oci_digest(gguf_digest);
        LOG_DBG("%s: Using validated digest: %s\n", __func__, gguf_digest.c_str());

        // Prepare local filename
        std::string model_filename = repo;
        std::replace(model_filename.begin(), model_filename.end(), '/', '_');
        model_filename += "_" + tag + ".gguf";
        std::string local_path = fs_get_cache_file(model_filename);

        const std::string blob_url = url_prefix + "/blobs/" + gguf_digest;
        common_download_opts opts;
        opts.bearer_token = token;
        const int http_status = common_download_file_single(blob_url, local_path, opts);
        if (!is_http_status_ok(http_status)) {
            throw std::runtime_error("Failed to download Docker Model");
        }

        LOG_INF("%s: Downloaded Docker Model to: %s\n", __func__, local_path.c_str());
        return local_path;
    } catch (const std::exception & e) {
        LOG_ERR("%s: Docker Model download failed: %s\n", __func__, e.what());
        throw;
    }
}

std::vector<common_cached_model_info> common_list_cached_models() {
    std::unordered_set<std::string> seen;
    std::vector<common_cached_model_info> result;

    auto files = hf_cache::get_cached_files();

    for (const auto & f : files) {
        auto split = get_gguf_split_info(f.path);
        if (split.index != 1 || split.tag.empty() ||
            !gguf_filename_is_model(f.path) ||
            gguf_filename_role(f.path) != common_hf_file_role::model) {
            continue;
        }
        if (seen.insert(f.repo_id + ":" + split.tag).second) {
            result.push_back({f.repo_id, split.tag});
        }
    }

    return result;
}
