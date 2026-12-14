// cpp-httplib must be included before sheredom/subprocess.h (which includes windows.h on Windows).
#include <cpp-httplib/httplib.h>
#include <sheredom/subprocess.h>

#include "inferssd/image-gen.h"
#include "server-common.h"

#include "common.h"
#include "log.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <filesystem>
#include <future>
#include <regex>
#include <sstream>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__) && defined(__MACH__)
#include <limits.h>
#include <mach-o/dyld.h>
#else
#include <limits.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

std::string trim_copy(const std::string & s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string to_lower_copy(const std::string & s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

std::string env_first(std::initializer_list<const char *> names) {
    for (const char * name : names) {
        if (!name) {
            continue;
        }
        const char * val = std::getenv(name);
        if (val && *val) {
            const std::string trimmed = trim_copy(val);
            if (!trimmed.empty()) {
                return trimmed;
            }
        }
    }
    return {};
}

bool is_regular_file_safe(const fs::path & p) {
    std::error_code ec;
    return !p.empty() && fs::exists(p, ec) && !ec && fs::is_regular_file(p, ec) && !ec;
}

bool is_directory_safe(const fs::path & p) {
    std::error_code ec;
    return !p.empty() && fs::exists(p, ec) && !ec && fs::is_directory(p, ec) && !ec;
}

std::string path_to_string(const fs::path & p) {
    return p.generic_string();
}

fs::path current_executable_dir() {
#if defined(_WIN32)
    wchar_t buf[32768] = { 0 };
    const DWORD len = GetModuleFileNameW(nullptr, buf, _countof(buf));
    if (len > 0 && len < _countof(buf)) {
        return fs::path(buf).parent_path();
    }
#elif defined(__APPLE__) && defined(__MACH__)
    char buf[PATH_MAX];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0) {
        std::error_code ec;
        auto can = fs::canonical(fs::path(buf), ec);
        return (ec ? fs::path(buf) : can).parent_path();
    }
#else
    char buf[PATH_MAX];
    const ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        return fs::path(buf).parent_path();
    }
#endif
    return {};
}

fs::path default_data_dir() {
#if defined(_WIN32)
    const std::string local = env_first({ "LOCALAPPDATA" });
    if (!local.empty()) {
        return fs::path(local) / "inferssd";
    }
    const std::string home = env_first({ "USERPROFILE", "HOME" });
    if (!home.empty()) {
        return fs::path(home) / "AppData" / "Local" / "inferssd";
    }
#else
    const std::string home = env_first({ "HOME" });
    if (!home.empty()) {
        return fs::path(home) / ".local" / "share" / "inferssd";
    }
#endif
    return {};
}

fs::path user_home_dir() {
    const std::string home = env_first({ "USERPROFILE", "HOME" });
    return home.empty() ? fs::path() : fs::path(home);
}

bool has_weight_extension(const std::string & filename_lower) {
    static const char * kExts[] = { ".gguf", ".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".bin" };
    for (const char * ext : kExts) {
        const size_t n = std::strlen(ext);
        if (filename_lower.size() > n &&
            filename_lower.compare(filename_lower.size() - n, n, ext) == 0) {
            return true;
        }
    }
    return false;
}

bool contains_any(const std::string & hay, std::initializer_list<const char *> needles) {
    for (const char * needle : needles) {
        if (hay.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool ends_with(const std::string & s, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

struct ranked_diffusion {
    int  score = -1;
    bool is_turbo = true;
};

ranked_diffusion rank_diffusion_file(const fs::path & p) {
    const std::string name = to_lower_copy(p.filename().string());
    if (!has_weight_extension(name)) {
        return {};
    }
    static const std::regex re_turbo(R"(z[_-]?image[_-]?turbo)");
    static const std::regex re_base(R"(z[_-]?image)");
    const bool is_turbo = std::regex_search(name, re_turbo);
    const bool is_base  = !is_turbo && std::regex_search(name, re_base) &&
                          !contains_any(name, { "vae", "tae", "control" });
    if (!is_turbo && !is_base) {
        return {};
    }

    int score = is_turbo ? 100 : 40;
    if (ends_with(name, ".gguf")) {
        score += 20;
    }
    if (contains_any(name, { "q4_k", "q4_0" })) {
        score += 15;
    } else if (contains_any(name, { "q5_0", "q5_k" })) {
        score += 14;
    } else if (contains_any(name, { "q3_k" })) {
        score += 12;
    } else if (contains_any(name, { "q6_k", "q8_0" })) {
        score += 10;
    } else if (contains_any(name, { "q2_k" })) {
        score += 6;
    }
    return { score, is_turbo };
}

int rank_llm_file(const fs::path & p) {
    const std::string name = to_lower_copy(p.filename().string());
    if (!has_weight_extension(name)) {
        return -1;
    }
    static const std::regex re_qwen3_4b(R"(qwen[_-]?3[_-]?4b)");
    if (!std::regex_search(name, re_qwen3_4b)) {
        return -1;
    }
    if (contains_any(name, { "mmproj", "vision" })) {
        return -1;
    }
    int score = 50;
    if (ends_with(name, ".gguf")) {
        score += 20;
    }
    if (contains_any(name, { "q4_k_m", "q4_0", "q4_k_s", "iq4_xs", "iq4_nl" })) {
        score += 15;
    } else if (contains_any(name, { "q5_k", "q5_0" })) {
        score += 13;
    } else if (contains_any(name, { "q3_k" })) {
        score += 11;
    } else if (contains_any(name, { "q6_k", "q8_0" })) {
        score += 9;
    } else if (contains_any(name, { "q2_k" })) {
        score += 5;
    }
    return score;
}

int rank_vae_file(const fs::path & p) {
    const std::string name = to_lower_copy(p.filename().string());
    if (!has_weight_extension(name) || name.find("tae") != std::string::npos) {
        return -1;
    }
    if (name == "ae.safetensors" || name == "ae.sft") {
        return 100;
    }
    if ((contains_any(name, { "flux", "z_image", "z-image" }) && name.find("vae") != std::string::npos) ||
        (name.rfind("ae_", 0) == 0 || name.rfind("ae-", 0) == 0)) {
        if (ends_with(name, ".safetensors") || ends_with(name, ".sft")) {
            return 80;
        }
    }
    const std::string parent = to_lower_copy(p.parent_path().filename().string());
    if (parent == "vae" && (ends_with(name, ".safetensors") || ends_with(name, ".sft"))) {
        return 60;
    }
    return -1;
}

int rank_tae_file(const fs::path & p) {
    const std::string name = to_lower_copy(p.filename().string());
    if (!has_weight_extension(name)) {
        return -1;
    }
    if (contains_any(name, { "taef1", "tae_flux", "tae-flux", "tae_z_image", "tae-z-image" })) {
        return 90;
    }
    const std::string parent = to_lower_copy(p.parent_path().filename().string());
    if ((parent == "vae" || parent == "vae_approx") && name.find("tae") != std::string::npos) {
        return 70;
    }
    return -1;
}

void collect_model_files(const fs::path & dir, int depth, int max_depth, std::vector<fs::path> & out) {
    std::error_code ec;
    for (auto it = fs::directory_iterator(dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
        const fs::path p = it->path();
        const std::string name = p.filename().string();
        if (name.empty() || name[0] == '.') {
            continue;
        }
        std::error_code st_ec;
        if (it->is_regular_file(st_ec) && !st_ec) {
            if (has_weight_extension(to_lower_copy(name))) {
                out.push_back(p);
            }
        } else if (depth < max_depth && it->is_directory(st_ec) && !st_ec) {
            collect_model_files(p, depth + 1, max_depth, out);
        }
    }
}

struct parsed_url {
    bool        valid = false;
    std::string scheme;
    std::string host;
    int         port = 80;
    std::string base_path;
};

parsed_url parse_http_url(const std::string & raw) {
    parsed_url out;
    const std::string s = trim_copy(raw);
    static const std::regex re(R"(^(https?)://(\[[^\]]+\]|[^:/?#]+)(?::(\d+))?([^?#]*)?)", std::regex::icase);
    std::smatch m;
    if (!std::regex_search(s, m, re)) {
        return out;
    }
    out.scheme = to_lower_copy(m[1].str());
    out.host   = m[2].str();
    if (out.host.size() >= 2 && out.host.front() == '[' && out.host.back() == ']') {
        out.host = out.host.substr(1, out.host.size() - 2);
    }
    if (m[3].matched) {
        try {
            out.port = std::stoi(m[3].str());
        } catch (...) {
            return out;
        }
    } else {
        out.port = (out.scheme == "https") ? 443 : 80;
    }
    if (out.port <= 0 || out.port > 65535) {
        return out;
    }
    out.base_path = m[4].matched ? m[4].str() : "";
    while (!out.base_path.empty() && out.base_path.back() == '/') {
        out.base_path.pop_back();
    }
    out.valid = true;
    return out;
}

server_image_gen_response make_error_response(int status, const std::string & message, const std::string & type) {
    const json err = {
        { "error", {
            { "message", message },
            { "type",    type },
            { "code",    status },
        }},
    };
    return { status, safe_json_to_str(err) };
}

struct probe_models_result {
    bool reachable    = false;
    bool ready        = false;
    bool is_sd_server = false;
};

probe_models_result probe_models_endpoint(const std::string & host, int port, int timeout_ms = 1000) {
    probe_models_result out;
    httplib::Client cli(host, port);
    const time_t sec = timeout_ms / 1000;
    const time_t usec = (timeout_ms % 1000) * 1000;
    cli.set_connection_timeout(sec, usec);
    cli.set_read_timeout(sec, usec);
    cli.set_write_timeout(sec, usec);
    auto res = cli.Get("/v1/models");
    if (!res) {
        return out;
    }
    out.reachable = true;
    if (res->status >= 200 && res->status < 300) {
        out.ready = true;
        try {
            const json parsed = json::parse(res->body);
            if (parsed.contains("data") && parsed.at("data").is_array()) {
                for (const auto & item : parsed.at("data")) {
                    if (item.is_object() && item.value("id", "") == "sd-cpp-local") {
                        out.is_sd_server = true;
                        break;
                    }
                }
            }
        } catch (...) {
            // Non-JSON 200 response still counts as reachable/ready.
        }
    }
    return out;
}

std::vector<server_image_gen_device> probe_sd_server_devices_subprocess(const std::string & binary_path) {
    std::vector<std::string> argv_storage = { binary_path, "--list-devices" };
    std::vector<const char *> argv;
    argv.reserve(argv_storage.size() + 1);
    for (const auto & s : argv_storage) {
        argv.push_back(s.c_str());
    }
    argv.push_back(nullptr);

    subprocess_s sub{};
    const int opts = subprocess_option_inherit_environment |
                     subprocess_option_no_window |
                     subprocess_option_combined_stdout_stderr;
    if (subprocess_create(argv.data(), opts, &sub) != 0) {
        return {};
    }

    std::vector<std::string> lines;
    std::thread reader([&]() {
        FILE * out = subprocess_stdout(&sub);
        if (!out) {
            return;
        }
        char buf[1024];
        while (std::fgets(buf, sizeof(buf), out) != nullptr) {
            std::string line(buf);
            while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
                line.pop_back();
            }
            lines.push_back(std::move(line));
        }
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (subprocess_alive(&sub)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            subprocess_terminate(&sub);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    int exit_code = 0;
    subprocess_join(&sub, &exit_code);
    if (reader.joinable()) {
        reader.join();
    }
    subprocess_destroy(&sub);
    return server_image_gen_parse_devices(lines);
}

} // namespace

// ---------- Config & Pure Helpers ----------

server_image_gen_config server_image_gen_config::from_params_and_env(const common_params & params) {
    server_image_gen_config cfg;
    cfg.external_url = !params.image_gen_url.empty()
        ? trim_copy(params.image_gen_url)
        : env_first({ "INFERSSD_IMAGE_GEN_URL", "WICI_IMAGE_GEN_URL" });
    cfg.sd_server_path = !params.sd_server_path.empty()
        ? trim_copy(params.sd_server_path)
        : env_first({ "INFERSSD_SD_SERVER_PATH", "WICI_SD_SERVER_PATH", "SD_SERVER_PATH" });
    cfg.zimage_dir = !params.zimage_dir.empty()
        ? trim_copy(params.zimage_dir)
        : env_first({ "INFERSSD_ZIMAGE_DIR", "WICI_ZIMAGE_DIR", "WICI_IMAGE_GEN_MODELS_DIR", "SD_MODEL_DIR" });
    cfg.diffusion_model_path = env_first({ "INFERSSD_ZIMAGE_DIFFUSION_MODEL", "WICI_ZIMAGE_DIFFUSION_MODEL" });
    cfg.llm_path             = env_first({ "INFERSSD_ZIMAGE_LLM", "WICI_ZIMAGE_LLM" });
    cfg.vae_path             = env_first({ "INFERSSD_ZIMAGE_VAE", "WICI_ZIMAGE_VAE" });
    cfg.tae_path             = env_first({ "INFERSSD_ZIMAGE_TAE", "WICI_ZIMAGE_TAE" });

    const std::string backend = !params.image_gen_backend.empty()
        ? trim_copy(params.image_gen_backend)
        : env_first({ "INFERSSD_IMAGE_GEN_BACKEND", "WICI_IMAGE_GEN_BACKEND" });
    if (!backend.empty()) {
        cfg.backend = backend;
    }

    if (params.image_gen_idle_seconds >= 0) {
        cfg.idle_shutdown_seconds = params.image_gen_idle_seconds;
    } else {
        const std::string idle_env = env_first({ "INFERSSD_IMAGE_GEN_IDLE_SECONDS", "WICI_IMAGE_GEN_IDLE_SECONDS" });
        if (!idle_env.empty()) {
            try {
                const int parsed = std::stoi(idle_env);
                if (parsed >= 0) {
                    cfg.idle_shutdown_seconds = parsed;
                }
            } catch (...) {
                // Ignore invalid env value; keep default.
            }
        }
    }

    if (!params.models_dir.empty() && cfg.zimage_dir.empty()) {
        const fs::path candidate = fs::path(params.models_dir) / "z-image-turbo";
        if (is_directory_safe(candidate)) {
            cfg.zimage_dir = path_to_string(candidate);
        }
    }

    return cfg;
}

server_image_gen_size server_image_gen_normalize_size(const std::string & size, const std::string & default_size) {
    auto parse_dims = [](const std::string & raw, int & w, int & h) -> bool {
        const std::string s = to_lower_copy(trim_copy(raw));
        if (s.empty() || s == "auto") {
            return false;
        }
        static const std::regex re(R"(^(\d+)\s*x\s*(\d+)$)");
        std::smatch m;
        if (!std::regex_match(s, m, re)) {
            return false;
        }
        try {
            w = std::stoi(m[1].str());
            h = std::stoi(m[2].str());
        } catch (...) {
            return false;
        }
        return w > 0 && h > 0;
    };

    int w = 1024;
    int h = 1024;
    if (!parse_dims(size, w, h)) {
        if (!parse_dims(default_size, w, h)) {
            w = 1024;
            h = 1024;
        }
    }

    auto snap16 = [](int n) -> int {
        const int clamped = std::min(2048, std::max(64, n));
        const int rounded = static_cast<int>(std::lround(static_cast<double>(clamped) / 16.0)) * 16;
        return std::min(2048, std::max(64, rounded));
    };

    server_image_gen_size out;
    out.width    = snap16(w);
    out.height   = snap16(h);
    out.size_str = std::to_string(out.width) + "x" + std::to_string(out.height);
    return out;
}

int server_image_gen_resolve_steps(const std::string & quality, int base_steps, bool is_turbo) {
    const std::string q = to_lower_copy(trim_copy(quality));
    if (q.empty() || q == "auto" || q == "standard" || q == "medium") {
        return base_steps;
    }
    if (q == "low" || q == "fast" || q == "draft") {
        return is_turbo
            ? std::max(4, std::min(base_steps, 4))
            : std::max(8, static_cast<int>(std::lround(base_steps * 0.6)));
    }
    if (q == "high" || q == "hd") {
        return is_turbo ? std::max(base_steps, 12) : std::max(base_steps, 30);
    }
    return base_steps;
}

std::string server_image_gen_strip_data_uri(const std::string & b64) {
    const std::string trimmed = trim_copy(b64);
    static const std::regex re(R"(^data:image/[a-z0-9.+-]+;base64,)", std::regex::icase);
    std::smatch m;
    if (std::regex_search(trimmed, m, re)) {
        return trim_copy(trimmed.substr(static_cast<size_t>(m.length())));
    }
    return trimmed;
}

std::string server_image_gen_classify_backend(const std::string & name, const std::string & description) {
    const std::string n = to_lower_copy(trim_copy(name));
    const std::string d = to_lower_copy(trim_copy(description));
    if (n.rfind("cuda", 0) == 0) {
        return "cuda";
    }
    if (n.rfind("metal", 0) == 0 || n.rfind("mtl", 0) == 0 || d.find("apple") != std::string::npos) {
        return "metal";
    }
    if (n.rfind("vulkan", 0) == 0) {
        return "vulkan";
    }
    if (n.rfind("rocm", 0) == 0 || n.rfind("hip", 0) == 0) {
        return "rocm";
    }
    if (n.rfind("sycl", 0) == 0) {
        return "sycl";
    }
    if (n == "cpu" || n.rfind("cpu", 0) == 0) {
        return "cpu";
    }
    return {};
}

std::vector<server_image_gen_device> server_image_gen_parse_devices(const std::vector<std::string> & lines) {
    std::vector<server_image_gen_device> devices;
    std::vector<std::string> seen;
    for (const auto & raw : lines) {
        const std::string line = trim_copy(raw);
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) {
            continue;
        }
        const std::string name = trim_copy(line.substr(0, tab));
        const std::string desc = trim_copy(line.substr(tab + 1));
        if (name.empty() || name.find(' ') != std::string::npos || name.find(':') != std::string::npos) {
            continue;
        }
        const std::string backend = server_image_gen_classify_backend(name, desc);
        if (backend.empty()) {
            continue;
        }
        const std::string key = to_lower_copy(name);
        if (std::find(seen.begin(), seen.end(), key) != seen.end()) {
            continue;
        }
        seen.push_back(key);
        devices.push_back({ name, desc, backend });
    }
    return devices;
}

server_image_gen_device server_image_gen_select_device(
        const std::vector<server_image_gen_device> & devices,
        const std::string & requested) {
    if (devices.empty()) {
        return {};
    }
    const std::string req = to_lower_copy(trim_copy(requested));
    if (req.empty() || req == "auto") {
        static const char * kPriority[] = { "cuda", "metal", "vulkan", "rocm", "sycl", "cpu" };
        for (const char * family : kPriority) {
            for (const auto & dev : devices) {
                if (dev.backend == family) {
                    return dev;
                }
            }
        }
        return devices.front();
    }
    for (const auto & dev : devices) {
        if (to_lower_copy(dev.name) == req) {
            return dev;
        }
    }
    for (const auto & dev : devices) {
        if (dev.backend == req) {
            return dev;
        }
    }
    return {};
}

std::string server_image_gen_discover_binary(const server_image_gen_config & cfg) {
#if defined(_WIN32)
    const char * exe_name = "sd-server.exe";
#else
    const char * exe_name = "sd-server";
#endif
    std::vector<fs::path> candidates;
    auto push = [&](const fs::path & p) {
        if (!p.empty()) {
            candidates.push_back(p);
        }
    };

    if (!cfg.sd_server_path.empty()) {
        return is_regular_file_safe(fs::path(cfg.sd_server_path)) ? cfg.sd_server_path : std::string();
    }
    const std::string env_bin = env_first({ "INFERSSD_SD_SERVER_PATH", "WICI_SD_SERVER_PATH", "SD_SERVER_PATH" });
    if (!env_bin.empty()) {
        push(fs::path(env_bin));
    }

    const fs::path exe_dir = current_executable_dir();
    if (!exe_dir.empty()) {
        push(exe_dir / exe_name);
        push(exe_dir / "bin" / exe_name);
    }

    const fs::path data = default_data_dir();
    if (!data.empty()) {
        push(data / "bin" / exe_name);
        push(data / "image-gen" / "bin" / exe_name);
        push(data / "image-gen" / exe_name);
    }

#if !defined(_WIN32)
    const fs::path home = user_home_dir();
    if (!home.empty()) {
        push(home / ".local" / "bin" / exe_name);
    }
#endif

    for (const auto & c : candidates) {
        if (is_regular_file_safe(c)) {
            return path_to_string(c);
        }
    }
    return {};
}

server_image_gen_models server_image_gen_discover_models(const server_image_gen_config & cfg) {
    server_image_gen_models result;

    const std::string exp_diff = !cfg.diffusion_model_path.empty()
        ? cfg.diffusion_model_path
        : env_first({ "INFERSSD_ZIMAGE_DIFFUSION_MODEL", "WICI_ZIMAGE_DIFFUSION_MODEL" });
    const std::string exp_llm = !cfg.llm_path.empty()
        ? cfg.llm_path
        : env_first({ "INFERSSD_ZIMAGE_LLM", "WICI_ZIMAGE_LLM" });
    const std::string exp_vae = !cfg.vae_path.empty()
        ? cfg.vae_path
        : env_first({ "INFERSSD_ZIMAGE_VAE", "WICI_ZIMAGE_VAE" });
    const std::string exp_tae = !cfg.tae_path.empty()
        ? cfg.tae_path
        : env_first({ "INFERSSD_ZIMAGE_TAE", "WICI_ZIMAGE_TAE" });

    if (!exp_diff.empty() && !exp_llm.empty() && (!exp_vae.empty() || !exp_tae.empty())) {
        if (!is_regular_file_safe(exp_diff)) {
            result.missing.push_back("diffusion_model (" + exp_diff + ")");
        }
        if (!is_regular_file_safe(exp_llm)) {
            result.missing.push_back("llm (" + exp_llm + ")");
        }
        if (!exp_vae.empty() && !is_regular_file_safe(exp_vae)) {
            result.missing.push_back("vae (" + exp_vae + ")");
        }
        if (!exp_tae.empty() && !is_regular_file_safe(exp_tae)) {
            result.missing.push_back("tae (" + exp_tae + ")");
        }
        if (!result.missing.empty()) {
            result.searched_dirs.push_back(path_to_string(fs::path(exp_diff).parent_path()));
            return result;
        }
        result.ready           = true;
        result.diffusion_model = path_to_string(fs::path(exp_diff));
        result.llm             = path_to_string(fs::path(exp_llm));
        result.vae             = exp_vae.empty() ? "" : path_to_string(fs::path(exp_vae));
        result.tae             = exp_tae.empty() ? "" : path_to_string(fs::path(exp_tae));
        result.model_dir       = !cfg.zimage_dir.empty()
            ? path_to_string(fs::path(cfg.zimage_dir))
            : path_to_string(fs::path(exp_diff).parent_path());
        result.variant         = to_lower_copy(fs::path(exp_diff).filename().string()).find("turbo") != std::string::npos
            ? "turbo"
            : "base";
        return result;
    }

    std::vector<fs::path> dirs;
    auto push_dir = [&](const fs::path & d) {
        if (d.empty()) {
            return;
        }
        const std::string s = path_to_string(d);
        for (const auto & existing : dirs) {
            if (path_to_string(existing) == s) {
                return;
            }
        }
        dirs.push_back(d);
        result.searched_dirs.push_back(s);
    };

    if (!cfg.zimage_dir.empty()) {
        push_dir(fs::path(cfg.zimage_dir));
    }
    const std::string env_dir = env_first({
        "INFERSSD_ZIMAGE_DIR", "WICI_ZIMAGE_DIR", "WICI_IMAGE_GEN_MODELS_DIR", "SD_MODEL_DIR"
    });
    if (!env_dir.empty()) {
        push_dir(fs::path(env_dir));
    }
    const fs::path data = default_data_dir();
    if (!data.empty()) {
        push_dir(data / "models" / "z-image-turbo");
        push_dir(data / "models" / "Z-Image-Turbo");
        push_dir(data / "models" / "z_image_turbo");
        push_dir(data / "image-gen" / "models");
        push_dir(data / "models");
    }
    const fs::path home = user_home_dir();
    if (!home.empty()) {
        push_dir(home / ".cache" / "z-image-turbo");
    }

    std::vector<std::string> best_missing = {
        "diffusion_model (z_image_turbo-*.gguf)",
        "llm (Qwen3-4B-*.gguf)",
        "vae (ae.safetensors)",
    };

    for (const auto & dir : dirs) {
        if (!is_directory_safe(dir)) {
            continue;
        }
        std::vector<fs::path> files;
        collect_model_files(dir, 0, 2, files);

        fs::path best_diff;
        int      best_diff_score = -1;
        bool     best_diff_turbo = true;
        if (!exp_diff.empty() && is_regular_file_safe(exp_diff)) {
            best_diff       = fs::path(exp_diff);
            best_diff_score = 999;
            best_diff_turbo = to_lower_copy(best_diff.filename().string()).find("turbo") != std::string::npos;
        }

        fs::path best_llm;
        int      best_llm_score = -1;
        if (!exp_llm.empty() && is_regular_file_safe(exp_llm)) {
            best_llm       = fs::path(exp_llm);
            best_llm_score = 999;
        }

        fs::path best_vae;
        int      best_vae_score = -1;
        if (!exp_vae.empty() && is_regular_file_safe(exp_vae)) {
            best_vae       = fs::path(exp_vae);
            best_vae_score = 999;
        }

        fs::path best_tae;
        int      best_tae_score = -1;
        if (!exp_tae.empty() && is_regular_file_safe(exp_tae)) {
            best_tae       = fs::path(exp_tae);
            best_tae_score = 999;
        }

        for (const auto & f : files) {
            const auto dr = rank_diffusion_file(f);
            if (dr.score > best_diff_score) {
                best_diff       = f;
                best_diff_score = dr.score;
                best_diff_turbo = dr.is_turbo;
            }
            const int lr = rank_llm_file(f);
            if (lr > best_llm_score) {
                best_llm       = f;
                best_llm_score = lr;
            }
            const int vr = rank_vae_file(f);
            if (vr > best_vae_score) {
                best_vae       = f;
                best_vae_score = vr;
            }
            const int tr = rank_tae_file(f);
            if (tr > best_tae_score) {
                best_tae       = f;
                best_tae_score = tr;
            }
        }

        std::vector<std::string> missing;
        if (best_diff_score < 0) {
            missing.push_back("diffusion_model (z_image_turbo-*.gguf)");
        }
        if (best_llm_score < 0) {
            missing.push_back("llm (Qwen3-4B-*.gguf)");
        }
        if (best_vae_score < 0 && best_tae_score < 0) {
            missing.push_back("vae (ae.safetensors)");
        }

        if (missing.empty()) {
            result.ready           = true;
            result.model_dir       = path_to_string(dir);
            result.diffusion_model = path_to_string(best_diff);
            result.llm             = path_to_string(best_llm);
            if (best_vae_score >= 0) {
                result.vae = path_to_string(best_vae);
            } else if (best_tae_score >= 0) {
                result.tae = path_to_string(best_tae);
            }
            result.variant = best_diff_turbo ? "turbo" : "base";
            return result;
        }
        if (missing.size() < best_missing.size()) {
            best_missing = std::move(missing);
        }
    }

    result.missing = std::move(best_missing);
    return result;
}

std::vector<std::string> server_image_gen_build_args(
        const server_image_gen_config & cfg,
        int port,
        const server_image_gen_models & models,
        const std::string & backend_device) {
    const bool is_turbo = (models.variant != "base");
    const int steps = cfg.steps > 0 ? cfg.steps : (is_turbo ? 8 : 20);
    const double cfg_scale = cfg.cfg_scale > 0.0 ? cfg.cfg_scale : (is_turbo ? 1.0 : 5.0);

    auto format_float = [](double v) -> std::string {
        std::ostringstream oss;
        oss << v;
        return oss.str();
    };

    std::vector<std::string> args = {
        "--listen-ip",       cfg.host_ip.empty() ? "127.0.0.1" : cfg.host_ip,
        "--listen-port",     std::to_string(port),
        "--model-dir",       models.model_dir,
        "--diffusion-model", models.diffusion_model,
        "--llm",             models.llm,
    };

    if (!models.vae.empty()) {
        args.push_back("--vae");
        args.push_back(models.vae);
    } else if (!models.tae.empty()) {
        args.push_back("--tae");
        args.push_back(models.tae);
    }

    if (!backend_device.empty()) {
        args.push_back("--backend");
        args.push_back(backend_device);
    }

    args.push_back("--cfg-scale");
    args.push_back(format_float(cfg_scale));
    args.push_back("--steps");
    args.push_back(std::to_string(steps));
    args.push_back("--sampling-method");
    args.push_back(cfg.sampling_method.empty() ? "euler" : cfg.sampling_method);

    if (cfg.offload_to_cpu) {
        args.push_back("--offload-to-cpu");
    }
    if (cfg.vae_tiling) {
        args.push_back("--vae-tiling");
    }
    if (!cfg.flash_attn.empty() && cfg.flash_attn != "auto") {
        args.push_back("--flash-attn");
        args.push_back(cfg.flash_attn);
    }
    if (cfg.weight_residency_ttl_sec >= 0) {
        args.push_back("--weight-residency-ttl");
        args.push_back(std::to_string(cfg.weight_residency_ttl_sec));
    }
    for (const auto & extra : cfg.extra_args) {
        args.push_back(extra);
    }
    return args;
}

json server_image_gen_build_payload(
        const json & req_body,
        const server_image_gen_config & cfg,
        bool use_sd_cpp_extra_args,
        bool is_turbo) {
    std::string prompt = req_body.contains("prompt") && req_body.at("prompt").is_string()
        ? trim_copy(req_body.at("prompt").get<std::string>())
        : "";
    const std::string raw_size = req_body.contains("size") && req_body.at("size").is_string()
        ? req_body.at("size").get<std::string>()
        : "";
    const std::string quality = req_body.contains("quality") && req_body.at("quality").is_string()
        ? req_body.at("quality").get<std::string>()
        : "";
    int n = 1;
    if (req_body.contains("n") && req_body.at("n").is_number_integer()) {
        n = std::max(1, std::min(4, req_body.at("n").get<int>()));
    }

    const auto norm = server_image_gen_normalize_size(raw_size, cfg.default_size);

    if (use_sd_cpp_extra_args) {
        const int base_steps = cfg.steps > 0 ? cfg.steps : (is_turbo ? 8 : 20);
        const double cfg_scale = cfg.cfg_scale > 0.0 ? cfg.cfg_scale : (is_turbo ? 1.0 : 5.0);
        const int steps = server_image_gen_resolve_steps(quality, base_steps, is_turbo);
        const json extra = {
            { "sample_params", {
                { "sample_steps", steps },
                { "guidance", { { "txt_cfg", cfg_scale } } },
            }},
        };
        prompt += " <sd_cpp_extra_args>" + extra.dump() + "</sd_cpp_extra_args>";
    }

    return json {
        { "prompt",          prompt },
        { "n",               n },
        { "size",            norm.size_str },
        { "response_format", "b64_json" },
        { "output_format",   "png" },
    };
}

// ---------- Managed Sidecar Runtime ----------

struct server_image_gen::managed_proc {
    subprocess_s sub{};
    bool         created = false;
    std::thread  log_thread;
    std::mutex   log_mutex;
    std::deque<std::string> recent_logs;

    void push_log(const std::string & line) {
        std::lock_guard<std::mutex> lock(log_mutex);
        recent_logs.push_back(line);
        while (recent_logs.size() > 25) {
            recent_logs.pop_front();
        }
    }

    std::string log_tail(size_t max_lines = 5) {
        std::lock_guard<std::mutex> lock(log_mutex);
        std::string out;
        const size_t start = recent_logs.size() > max_lines ? recent_logs.size() - max_lines : 0;
        for (size_t i = start; i < recent_logs.size(); ++i) {
            if (!out.empty()) {
                out += " | ";
            }
            out += recent_logs[i];
        }
        return out;
    }

    bool alive() {
        return created && subprocess_alive(&sub) != 0;
    }

    void stop() {
        if (!created) {
            return;
        }
        if (subprocess_alive(&sub)) {
            subprocess_terminate(&sub);
        }
        int exit_code = 0;
        subprocess_join(&sub, &exit_code);
        if (log_thread.joinable()) {
            log_thread.join();
        }
        subprocess_destroy(&sub);
        created = false;
    }

    ~managed_proc() {
        stop();
    }
};

server_image_gen::server_image_gen(server_image_gen_config config)
    : cfg(std::move(config)),
      last_activity(std::chrono::steady_clock::now()) {}

server_image_gen::~server_image_gen() {
    shutdown();
}

void server_image_gen::shutdown() {
    std::unique_ptr<managed_proc> to_stop;
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lock(proc_mutex);
        stopping = true;
        to_stop = std::move(proc);
        bound_port = 0;
        proc_cv.notify_all();
    }
    if (to_stop) {
        to_stop->stop();
    }
    {
        std::unique_lock<std::mutex> lock(proc_mutex);
        proc_cv.wait(lock, [this]() { return !in_flight; });
        if (watchdog_thread.joinable()) {
            to_join = std::move(watchdog_thread);
        }
        watchdog_started = false;
    }
    if (to_join.joinable()) {
        to_join.join();
    }
}

bool server_image_gen::is_running() const {
    std::lock_guard<std::mutex> lock(proc_mutex);
    return proc && proc->alive();
}

int server_image_gen::active_port() const {
    std::lock_guard<std::mutex> lock(proc_mutex);
    return (proc && proc->alive()) ? bound_port : 0;
}

std::string server_image_gen::active_backend() const {
    std::lock_guard<std::mutex> lock(proc_mutex);
    return bound_backend;
}

void server_image_gen::terminate_managed_locked() {
    if (!proc) {
        return;
    }
    auto old = std::move(proc);
    bound_port = 0;
    old->stop();
}

void server_image_gen::start_watchdog_locked() {
    if (watchdog_started || cfg.idle_shutdown_seconds <= 0) {
        return;
    }
    watchdog_started = true;
    watchdog_thread = std::thread([this]() { watchdog_loop(); });
}

void server_image_gen::watchdog_loop() {
    std::unique_lock<std::mutex> lock(proc_mutex);
    while (!stopping) {
        if (!proc || in_flight || cfg.idle_shutdown_seconds <= 0) {
            proc_cv.wait(lock, [this]() {
                return stopping || (proc && !in_flight && cfg.idle_shutdown_seconds > 0);
            });
            continue;
        }
        const auto deadline = last_activity + std::chrono::seconds(cfg.idle_shutdown_seconds);
        if (std::chrono::steady_clock::now() >= deadline) {
            LOG_INF("image-gen: idle timeout (%ds) reached; stopping sd-server on port %d to free VRAM\n",
                    cfg.idle_shutdown_seconds, bound_port);
            terminate_managed_locked();
            continue;
        }
        proc_cv.wait_until(lock, deadline);
    }
}

std::string server_image_gen::resolve_backend_device(const std::string & binary_path) {
    if (cached_devices_binary != binary_path) {
        cached_devices        = probe_sd_server_devices_subprocess(binary_path);
        cached_devices_binary = binary_path;
    }
    const auto chosen = server_image_gen_select_device(cached_devices, cfg.backend);
    if (!chosen.name.empty()) {
        return chosen.name;
    }
    const std::string req = trim_copy(cfg.backend);
    if (!req.empty() && to_lower_copy(req) != "auto") {
        return req;
    }
    return {};
}

int server_image_gen::pick_free_port(const std::function<bool()> & should_stop) const {
    const std::string host = cfg.host_ip.empty() ? "127.0.0.1" : cfg.host_ip;
    const int range = std::max(1, cfg.port_range);
    for (int offset = 0; offset < range; ++offset) {
        if (should_stop && should_stop()) {
            return -1;
        }
        const int port = cfg.base_port + offset;
        const auto probe = probe_models_endpoint(host, port, 500);
        if (!probe.reachable) {
            return port;
        }
    }
    return 0;
}

bool server_image_gen::ensure_managed_running(
        const std::function<bool()> & should_stop,
        std::string & err_out,
        int & err_status) {
    {
        std::lock_guard<std::mutex> lock(proc_mutex);
        if (stopping) {
            err_status = 503;
            err_out = "Image generation service is shutting down.";
            return false;
        }
        if (proc && proc->alive() && bound_port > 0) {
            return true;
        }
        if (proc) {
            terminate_managed_locked();
        }
    }

    const std::string binary_path = server_image_gen_discover_binary(cfg);
    if (binary_path.empty()) {
        err_status = 503;
        err_out = "Local image generation is not configured: sd-server binary not found. "
                  "Pass --sd-server-path / --image-gen-url or set INFERSSD_SD_SERVER_PATH / INFERSSD_IMAGE_GEN_URL.";
        return false;
    }

    const auto models = server_image_gen_discover_models(cfg);
    if (!models.ready) {
        std::string missing_str;
        for (size_t i = 0; i < models.missing.size(); ++i) {
            if (i > 0) {
                missing_str += ", ";
            }
            missing_str += models.missing[i];
        }
        err_status = 503;
        err_out = "Z-Image-Turbo model files incomplete (missing: " + missing_str + "). "
                  "Pass --zimage-dir or set INFERSSD_ZIMAGE_DIR with diffusion_model, Qwen3-4B llm, and FLUX ae.safetensors VAE.";
        return false;
    }

    const int port = pick_free_port(should_stop);
    if (port < 0) {
        err_status = 499;
        err_out = "Image generation request cancelled.";
        return false;
    }
    if (port == 0) {
        err_status = 503;
        err_out = "No free local port available for sd-server in range " +
                  std::to_string(cfg.base_port) + "-" +
                  std::to_string(cfg.base_port + std::max(1, cfg.port_range) - 1) + ".";
        return false;
    }

    const std::string backend_device = resolve_backend_device(binary_path);
    const auto args = server_image_gen_build_args(cfg, port, models, backend_device);

    std::vector<std::string> argv_storage;
    argv_storage.reserve(args.size() + 1);
    argv_storage.push_back(binary_path);
    for (const auto & a : args) {
        argv_storage.push_back(a);
    }
    std::vector<const char *> argv;
    argv.reserve(argv_storage.size() + 1);
    for (const auto & s : argv_storage) {
        argv.push_back(s.c_str());
    }
    argv.push_back(nullptr);

    auto spawned = std::make_unique<managed_proc>();
    const int opts = subprocess_option_inherit_environment |
                     subprocess_option_no_window |
                     subprocess_option_combined_stdout_stderr;
    if (subprocess_create(argv.data(), opts, &spawned->sub) != 0) {
        err_status = 502;
        err_out = "Failed to spawn sd-server at " + binary_path;
        return false;
    }
    spawned->created = true;
    managed_proc * raw_proc = spawned.get();
    spawned->log_thread = std::thread([raw_proc]() {
        FILE * out = subprocess_stdout(&raw_proc->sub);
        if (!out) {
            return;
        }
        char buf[1024];
        while (std::fgets(buf, sizeof(buf), out) != nullptr) {
            std::string line(buf);
            while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
                line.pop_back();
            }
            if (!line.empty()) {
                raw_proc->push_log(line);
            }
        }
    });

    LOG_INF("image-gen: spawned sd-server on %s:%d (backend=%s, variant=%s)\n",
            (cfg.host_ip.empty() ? "127.0.0.1" : cfg.host_ip.c_str()),
            port,
            backend_device.empty() ? "auto" : backend_device.c_str(),
            models.variant.c_str());

    const std::string host = cfg.host_ip.empty() ? "127.0.0.1" : cfg.host_ip;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1000, cfg.startup_timeout_ms));
    bool ready = false;
    while (std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard<std::mutex> lock(proc_mutex);
            if (stopping) {
                err_status = 503;
                err_out = "Image generation service was stopped during startup.";
                spawned->stop();
                return false;
            }
        }
        if (should_stop && should_stop()) {
            err_status = 499;
            err_out = "Image generation aborted while waiting for sd-server startup.";
            spawned->stop();
            return false;
        }
        if (!spawned->alive()) {
            const std::string tail = spawned->log_tail();
            err_status = 502;
            err_out = "sd-server exited prematurely during startup" + (tail.empty() ? "." : (": " + tail));
            spawned->stop();
            return false;
        }
        const auto probe = probe_models_endpoint(host, port, 1000);
        if (probe.ready) {
            ready = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    if (!ready) {
        const std::string tail = spawned->log_tail();
        err_status = 504;
        err_out = "sd-server did not become ready within " + std::to_string(cfg.startup_timeout_ms) + "ms" +
                  (tail.empty() ? "." : (": " + tail));
        spawned->stop();
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(proc_mutex);
        if (stopping) {
            err_status = 503;
            err_out = "Image generation service was stopped during startup.";
            spawned->stop();
            return false;
        }
        proc          = std::move(spawned);
        bound_port    = port;
        bound_backend = backend_device.empty() ? "auto" : backend_device;
        bound_variant = models.variant;
        last_activity = std::chrono::steady_clock::now();
        start_watchdog_locked();
        proc_cv.notify_all();
    }
    return true;
}

server_image_gen_response server_image_gen::handle_generations(
        const std::string & raw_body,
        const std::function<bool()> & should_stop) {
    json req_body;
    try {
        req_body = json::parse(raw_body);
    } catch (const std::exception & e) {
        return make_error_response(400, std::string("Invalid JSON request body: ") + e.what(), "invalid_request_error");
    }
    if (!req_body.is_object()) {
        return make_error_response(400, "Request body must be a JSON object.", "invalid_request_error");
    }
    if (!req_body.contains("prompt") || !req_body.at("prompt").is_string() ||
        trim_copy(req_body.at("prompt").get<std::string>()).empty()) {
        return make_error_response(400, "\"prompt\" must be a non-empty string.", "invalid_request_error");
    }

    if (cfg.external_url.empty()) {
        if (to_lower_copy(req_body.at("prompt").get_ref<const std::string &>()).find("sd_cpp_extra_args") != std::string::npos) {
            return make_error_response(400, "Reserved image worker arguments in prompt.", "invalid_request_error");
        }
        if (cfg.sd_server_path.empty() && cfg.zimage_dir.empty() && cfg.diffusion_model_path.empty()) {
            return make_error_response(503, "Local image generation is not configured.", "server_error");
        }
    }

    // Wait for the single image slot without trapping disconnected clients behind a slow job.
    constexpr auto poll_interval = std::chrono::milliseconds(50);
    for (;;) {
        if (should_stop && should_stop()) {
            return make_error_response(499, "Image generation request cancelled.", "cancelled_error");
        }
        std::unique_lock<std::mutex> lock(proc_mutex);
        if (stopping) {
            return make_error_response(503, "Image generation service is shutting down.", "server_error");
        }
        if (!in_flight) {
            in_flight = true;
            proc_cv.notify_all();
            break;
        }
        proc_cv.wait_for(lock, poll_interval, [this]() { return stopping || !in_flight; });
    }

    struct flight_guard {
        server_image_gen * self;
        ~flight_guard() {
            std::lock_guard<std::mutex> lock(self->proc_mutex);
            self->in_flight     = false;
            self->last_activity = std::chrono::steady_clock::now();
            self->proc_cv.notify_all();
        }
    } guard{ this };

    std::string target_scheme = "http";
    std::string target_host   = cfg.host_ip.empty() ? "127.0.0.1" : cfg.host_ip;
    int         target_port   = 0;
    std::string target_path   = "/v1/images/generations";
    bool        managed       = false;
    bool        is_turbo      = true;

    if (!cfg.external_url.empty()) {
        const auto parsed = parse_http_url(cfg.external_url);
        if (!parsed.valid) {
            return make_error_response(500, "Invalid image generation URL.", "server_error");
        }
        target_scheme = parsed.scheme;
        target_host   = parsed.host;
        target_port   = parsed.port;
        target_path   = parsed.base_path + "/v1/images/generations";
    } else {
        std::string err_msg;
        int err_status = 503;
        if (!ensure_managed_running(should_stop, err_msg, err_status)) {
            return make_error_response(err_status, err_msg, err_status == 499 ? "cancelled_error" : "server_error");
        }
        std::lock_guard<std::mutex> lock(proc_mutex);
        target_port = bound_port;
        is_turbo    = (bound_variant != "base");
        managed     = true;
    }

    const json payload = server_image_gen_build_payload(req_body, cfg, managed, is_turbo);
    const std::string payload_str = safe_json_to_str(payload);

    std::unique_ptr<httplib::ClientImpl> cli;
    if (target_scheme == "https") {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
        cli.reset(new httplib::SSLClient(target_host, target_port));
#else
        return make_error_response(500, "HTTPS image generation URL requested, but TLS support is disabled in this build.", "server_error");
#endif
    } else {
        cli = std::make_unique<httplib::ClientImpl>(target_host, target_port);
    }
    const int req_timeout_sec = std::max(5, cfg.request_timeout_ms / 1000);
    cli->set_connection_timeout(10, 0);
    cli->set_write_timeout(30, 0);
    cli->set_read_timeout(req_timeout_sec, 0);

    // Keep disconnect checks on the request thread. ClientImpl::stop interrupts
    // a blocked read, and get() joins the POST before its client can be destroyed.
    auto pending = std::async(std::launch::async, [&]() {
        return cli->Post(target_path, payload_str, "application/json");
    });
    bool cancelled = false;
    while (pending.wait_for(poll_interval) != std::future_status::ready) {
        cancelled = cancelled || (should_stop && should_stop());
        if (cancelled || stopping) {
            cli->stop();
        }
    }
    auto upstream = pending.get();
    if (!upstream || cancelled || stopping) {
        // A dropped HTTP connection does not guarantee sd-server stopped
        // computing. Reap it before another request can acquire the slot.
        if (managed) {
            std::lock_guard<std::mutex> lock(proc_mutex);
            terminate_managed_locked();
        }
        if (stopping) {
            return make_error_response(503, "Image generation service is shutting down.", "server_error");
        }
        if (cancelled) {
            return make_error_response(499, "Image generation request cancelled.", "cancelled_error");
        }
        return make_error_response(502, "Failed to reach local image generator at " + target_host + ":" + std::to_string(target_port) + ".", "server_error");
    }
    if (upstream->status < 200 || upstream->status >= 300) {
        const std::string snippet = upstream->body.substr(0, 240);
        return make_error_response(
            upstream->status >= 400 && upstream->status < 600 ? upstream->status : 502,
            "Local image generator answered HTTP " + std::to_string(upstream->status) + (snippet.empty() ? "." : (": " + snippet)),
            "server_error");
    }

    json parsed;
    try {
        parsed = json::parse(upstream->body);
    } catch (const std::exception & e) {
        return make_error_response(502, std::string("Local image generator returned invalid JSON: ") + e.what(), "server_error");
    }

    if (!parsed.is_object() || !parsed.contains("data") || !parsed.at("data").is_array() || parsed.at("data").empty()) {
        return make_error_response(502, "Local image generator returned no image data.", "server_error");
    }

    json out_data = json::array();
    for (const auto & item : parsed.at("data")) {
        if (!item.is_object() || !item.contains("b64_json") || !item.at("b64_json").is_string()) {
            continue;
        }
        const std::string b64 = server_image_gen_strip_data_uri(item.at("b64_json").get<std::string>());
        if (b64.empty()) {
            continue;
        }
        json entry = { { "b64_json", b64 } };
        if (item.contains("revised_prompt") && item.at("revised_prompt").is_string() &&
            !item.at("revised_prompt").get<std::string>().empty()) {
            entry["revised_prompt"] = item.at("revised_prompt").get<std::string>();
        }
        out_data.push_back(std::move(entry));
    }

    if (out_data.empty()) {
        return make_error_response(502, "Local image generator returned no b64_json image.", "server_error");
    }

    const int64_t created = parsed.contains("created") && parsed.at("created").is_number_integer()
        ? parsed.at("created").get<int64_t>()
        : static_cast<int64_t>(std::time(nullptr));

    const json out_body = {
        { "created",       created },
        { "output_format", "png" },
        { "data",          std::move(out_data) },
    };
    return { 200, safe_json_to_str(out_body) };
}
