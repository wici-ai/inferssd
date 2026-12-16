// The state an iSWA cache saves for a position inside the batch it decoded last (llama_memory_i::state_write_at): the
// same positions, K and V as a run stopped at that position holds in the full layers, and the window the position
// before it attends to in the sliding-window layers.  Restored into the running cache and truncated as the server
// does with a checkpoint, then decoded on, the cache holds what a run that never stopped holds.  A small cache: one
// sliding-window layer (n_swa 4) and one full layer, K and V rows that name their position, layer and kind, batches
// of 8 positions, enough of them that the sliding-window half (256 cells) gives early cells to later positions; a
// standard window and a chunked one.  The first position each state holds is the one the cache reports for it.
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-iswa.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string & what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

namespace {

constexpr uint32_t N_EMBD   = 4;
constexpr uint32_t N_SWA    = 4;
constexpr uint32_t N_BATCH  = 8;
constexpr uint32_t KV_SIZE  = 1024;
constexpr int32_t  L_SWA    = 0;   // layer 0 slides, layer 1 is full
constexpr int32_t  L_FULL   = 1;
constexpr llama_state_seq_flags PARTIAL = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

struct io_vector : llama_io_write_i {
    std::vector<uint8_t> data;
    void write(const void * src, size_t size) override {
        const auto * p = static_cast<const uint8_t *>(src);
        data.insert(data.end(), p, p + size);
    }
    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        std::vector<uint8_t> tmp(size);
        ggml_backend_tensor_get(tensor, tmp.data(), offset, size);
        write(tmp.data(), size);
    }
    size_t n_bytes() override { return data.size(); }
};

struct io_reader : llama_io_read_i {
    const std::vector<uint8_t> & data;
    size_t pos = 0;
    explicit io_reader(const std::vector<uint8_t> & data) : data(data) {}
    const uint8_t * read(size_t size) override {
        require(pos + size <= data.size(), "state read past its end");
        const uint8_t * p = data.data() + pos;
        pos += size;
        return p;
    }
    void read_to(void * dst, size_t size) override { std::memcpy(dst, read(size), size); }
    size_t n_bytes() override { return pos; }
};

// one half of a state (llama_kv_cache::state_write_range's format, one stream, V not transposed) as position -> the
// K rows then the V rows of its layers: what attention can read, whatever cells held it
using half_state = std::map<llama_pos, std::vector<float>>;

half_state read_half(io_reader & in) {
    half_state out;
    uint32_t n_stream = 0, n_cells = 0;
    in.read_to(&n_stream, sizeof(n_stream));
    require(n_stream == 1, "one stream expected");
    in.read_to(&n_cells, sizeof(n_cells));
    if (n_cells == 0) {
        return out;
    }
    std::vector<llama_pos> pos(n_cells);
    for (uint32_t i = 0; i < n_cells; ++i) {
        uint32_t n_seq_id = 0;
        in.read_to(&pos[i], sizeof(pos[i]));
        in.read_to(&n_seq_id, sizeof(n_seq_id));
        require(n_seq_id == 1, "one sequence per cell expected");
        llama_seq_id seq_id = -1;
        in.read_to(&seq_id, sizeof(seq_id));
        require(seq_id == 0, "sequence 0 expected");
        require(out.emplace(pos[i], std::vector<float>()).second, "a position saved twice");
    }
    uint32_t v_trans = 1, n_layer = 0;
    in.read_to(&v_trans, sizeof(v_trans));
    in.read_to(&n_layer, sizeof(n_layer));
    require(v_trans == 0, "V not transposed expected");
    for (uint32_t kind = 0; kind < 2; ++kind) {
        for (uint32_t l = 0; l < n_layer; ++l) {
            int32_t type = -1;
            uint64_t row = 0;
            in.read_to(&type, sizeof(type));
            in.read_to(&row, sizeof(row));
            require(type == GGML_TYPE_F32 && row == N_EMBD * sizeof(float), "F32 rows of N_EMBD expected");
            for (uint32_t i = 0; i < n_cells; ++i) {
                const auto * v = reinterpret_cast<const float *>(in.read(row));
                out[pos[i]].insert(out[pos[i]].end(), v, v + N_EMBD);
            }
        }
    }
    return out;
}

// a state of the whole iSWA cache: the full half unless partial, then the sliding-window half
struct iswa_state {
    half_state full, swa;
    bool operator==(const iswa_state & other) const { return full == other.full && swa == other.swa; }
};

iswa_state parse(const std::vector<uint8_t> & data, bool partial) {
    io_reader in(data);
    iswa_state out;
    if (!partial) {
        out.full = read_half(in);
    }
    out.swa = read_half(in);
    require(in.pos == data.size(), "state has trailing bytes");
    return out;
}

// what a cache holding positions [0, n) and restored at n holds afterwards for each layer kind: every position in the
// full layer, the window of the position before n in the sliding-window layer
iswa_state expected(llama_pos n, llama_pos swa_from, bool partial) {
    auto rows = [](llama_pos p, int32_t il) {
        std::vector<float> r;
        for (float kind : {0.0f, 1.0f}) {
            r.insert(r.end(), {float(p), float(il), kind, 1.0f});
        }
        return r;
    };
    iswa_state out;
    for (llama_pos p = 0; p < n && !partial; ++p) {
        out.full[p] = rows(p, L_FULL);
    }
    for (llama_pos p = swa_from; p < n; ++p) {
        out.swa[p] = rows(p, L_SWA);
    }
    return out;
}

struct fixture {
    llama_model model{llama_model_default_params()};
    llama_vocab vocab;
    std::unique_ptr<llama_kv_cache_iswa> kv;

    explicit fixture(llama_swa_type swa_type = LLAMA_SWA_TYPE_STANDARD,
                     ggml_type type_k = GGML_TYPE_F32, ggml_type type_v = GGML_TYPE_F32, bool v_trans = false,
                     uint32_t kv_size = KV_SIZE, uint32_t n_swa = N_SWA, uint32_t n_ubatch = N_BATCH, bool swa_full = false) {
        auto & hp = model.hparams;
        hp.n_layer = 2;
        hp.n_embd = N_EMBD;
        hp.n_ctx_train = kv_size;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = hp.n_embd_head_v_full = N_EMBD;
        hp.n_embd_head_k_swa  = hp.n_embd_head_v_swa  = N_EMBD;
        hp.swa_type = swa_type;
        hp.n_swa = n_swa;
        hp.swa_layers.fill(0);
        hp.swa_layers[L_SWA] = 1;
        kv = std::make_unique<llama_kv_cache_iswa>(model, type_k, type_v, v_trans,
            /*offload*/ false, swa_full, /*unified*/ true, kv_size, /*n_seq_max*/ 1, n_ubatch, /*n_pad*/ 1,
            nullptr, nullptr);
    }

    // K and V of the ubatch's positions into the cells the cache gave them: (pos, layer, 0 = K / 1 = V, 1)
    static void write_rows(const llama_kv_cache_context * half, int32_t il, const llama_ubatch & ub) {
        ggml_init_params params = { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * idxs = half->build_input_k_idxs(ctx.get(), ub);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        half->set_input_k_idxs(idxs, &ub);
        ggml_tensor * k = half->get_k(ctx.get(), il)->view_src;
        ggml_tensor * v = half->get_v(ctx.get(), il)->view_src;
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            const int64_t cell = static_cast<const int64_t *>(idxs->data)[i];
            for (ggml_tensor * t : { k, v }) {
                const float row[N_EMBD] = { float(ub.pos[i]), float(il), t == k ? 0.0f : 1.0f, 1.0f };
                ggml_backend_tensor_set(t, row, cell * t->nb[1], sizeof(row));
            }
        }
    }

    // positions [p0, p1) of sequence 0, in batches of step counted from p0
    void decode(llama_pos p0, llama_pos p1, uint32_t step = N_BATCH, bool fit_each_pass = false) {
        for (llama_pos b0 = p0; b0 < p1; b0 += step) {
            const int32_t n = std::min<llama_pos>(step, p1 - b0);
            if (fit_each_pass) {
                require(kv->fit_cells(uint32_t(n)), "fit_cells failed");
            }
            std::vector<float> embd(size_t(n) * N_EMBD, 0.0f);
            std::vector<llama_pos> pos(n);
            std::vector<int32_t> n_seq_id(n, 1);
            llama_seq_id seq0 = 0;
            std::vector<llama_seq_id *> seq_id(n + 1, &seq0);
            seq_id[n] = nullptr;
            std::vector<int8_t> output(n, 0);
            for (int32_t i = 0; i < n; ++i) {
                pos[i] = b0 + i;
            }
            llama_batch batch = { n, nullptr, embd.data(), pos.data(), n_seq_id.data(), seq_id.data(), output.data() };
            llama_batch_allocr balloc(1);
            require(balloc.init(batch, vocab, kv.get(), N_EMBD, 1, false), "batch rejected");
            auto mctx = kv->init_batch(balloc, step, false);
            require(mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "no room for a batch");
            do {
                require(mctx->apply(), "batch not applied");
                const auto * ctx = static_cast<const llama_kv_cache_iswa_context *>(mctx.get());
                write_rows(ctx->get_base(), L_FULL, mctx->get_ubatch());
                write_rows(ctx->get_swa(), L_SWA, mctx->get_ubatch());
            } while (mctx->next());
        }
    }

    std::vector<uint8_t> save_at(llama_pos n, llama_state_seq_flags flags) const {
        io_vector out;
        kv->state_write_at(out, 0, flags, n);
        return out.data;
    }

    // the window of the position before n as the sliding-window half holds it
    std::vector<uint8_t> save_window(llama_pos from, llama_pos n, llama_state_seq_flags flags) const {
        io_vector out;
        if ((flags & PARTIAL) == 0) {
            kv->get_base()->state_write_range(out, 0, flags, std::numeric_limits<llama_pos>::min(), n - 1);
        }
        kv->get_swa()->state_write_range(out, 0, flags, from, n - 1);
        return out.data;
    }
};

// the first position the window of the position before n reaches back to: n_swa positions for a standard window, the
// start of its chunk for a chunked one
llama_pos window_from(llama_swa_type swa_type, llama_pos n) {
    return swa_type == LLAMA_SWA_TYPE_CHUNKED ? (n - 1) / N_SWA * N_SWA : n - N_SWA;
}

// A decodes [0, 304) in batches of 8; the sliding-window half (256 cells) has given early cells away
int check_states(llama_swa_type swa_type) {
    const std::string kind = swa_type == LLAMA_SWA_TYPE_CHUNKED ? "chunked: " : "standard: ";
    const llama_pos m = 304, last = m - N_BATCH;
    fixture a(swa_type);
    a.decode(0, m);
    require(a.kv->seq_pos_max(0) == m - 1, kind + "A holds the wrong last position");
    for (llama_pos n = last + 1; n <= m; ++n) {
        require(a.kv->state_can_write_at(0, n), kind + "no earlier state inside the last batch at " + std::to_string(n));
    }
    for (llama_pos n : { 0, 20, m + 1 }) {
        require(!a.kv->state_can_write_at(0, n), kind + "an earlier state that cannot be at " + std::to_string(n));
    }
    require(!a.kv->state_can_write_at(-1, m), kind + "an earlier state of no sequence");

    int checked = 0;
    for (llama_pos n = last + 1; n < m; ++n) {
        const llama_pos from = window_from(swa_type, n);   // the window of position n - 1
        require(a.kv->state_pos_min_at(0, n) == from, kind + "the earlier state's first position at " + std::to_string(n));
        // B stops at n: its window and full layer, whatever else its cells still hold
        fixture b(swa_type);
        b.decode(0, n);
        for (llama_state_seq_flags flags : { PARTIAL, llama_state_seq_flags(0) }) {
            const bool partial = flags == PARTIAL;
            const auto at = a.save_at(n, flags);
            const auto stopped = b.save_window(from, n, flags);
            require(parse(at, partial) == parse(stopped, partial), kind + "earlier state differs from a run stopped at " +
                std::to_string(n));
            require(parse(at, partial) == expected(n, from, partial), kind + "earlier state holds other rows at " +
                std::to_string(n));
            ++checked;
        }

        // the server's checkpoint: restore the partial state into the running cache, drop the positions from the
        // one before n (the server evaluates it again), decode to m; the cache then holds what A held at m
        fixture c(swa_type);
        c.decode(0, m);
        const auto checkpoint = c.save_at(n, PARTIAL);
        io_reader in(checkpoint);
        c.kv->state_read(in, 0, PARTIAL);
        require(c.kv->seq_pos_min(0) == from && c.kv->seq_pos_max(0) == n - 1,
            kind + "restored window has other positions");
        require(c.kv->seq_rm(0, n - 1, -1), kind + "restored state cannot be truncated");
        c.decode(n - 1, m);
        const llama_pos from_m = window_from(swa_type, m);
        require(parse(c.save_window(from_m, m, 0), false) == parse(a.save_window(from_m, m, 0), false),
            kind + "decoding on from the checkpoint at " + std::to_string(n) + " differs from never stopping");
    }

    // a state saved at the current position matches state_write() and trims dead SWA cells outside the window
    io_vector whole;
    a.kv->state_write(whole, 0, 0);
    const llama_pos from_m = window_from(swa_type, m);
    require(a.save_at(m, 0) == whole.data, kind + "the current state differs from state_write()");
    require(parse(whole.data, false) == expected(m, from_m, false),
        kind + "the current state holds dead SWA rows outside the window");
    require(a.kv->state_pos_min_at(0, m) == from_m, kind + "the current state's first position");
    return checked;
}

// Regression test: growable compact SWA with one-pass n_ubatch == kv_size must recycle masked cells instead of
// growing linearly with context, and state_write() must serialize only the live sliding window (~n_swa rows)
// while swa_full preserves all past SWA rows.
void check_growable_swa_bound() {
    constexpr uint32_t kv_size = 4096;
    constexpr uint32_t n_swa   = 256;
    constexpr uint32_t step    = 256;
    constexpr llama_pos total  = 2560;

    // 1. Compact growable SWA with n_ubatch == kv_size (one-pass launch ceiling): multi-pass decode stays O(n_swa + step).
    fixture compact(LLAMA_SWA_TYPE_STANDARD, GGML_TYPE_F32, GGML_TYPE_F32, false, kv_size, n_swa, kv_size, false);
    require(compact.kv->get_swa()->get_can_grow(), "compact SWA cache must be growable");
    compact.decode(0, total, step, /*fit_each_pass=*/true);
    require(compact.kv->get_swa()->get_size() <= n_swa + step,
        "compact growable SWA grew past n_swa + ubatch (" + std::to_string(compact.kv->get_swa()->get_size()) + ")");
    require(!compact.kv->get_swa()->cells_short(step),
        "compact SWA must report enough reusable cells once stabilized");

    io_vector compact_full, compact_partial;
    compact.kv->state_write(compact_full, 0, 0);
    compact.kv->state_write(compact_partial, 0, PARTIAL);
    const auto parsed_full    = parse(compact_full.data, false);
    const auto parsed_partial = parse(compact_partial.data, true);
    require(parsed_full.full.size() == size_t(total), "full state missing base rows");
    require(parsed_full.swa.size() == n_swa, "full state wrote dead SWA rows");
    require(parsed_partial.swa.size() == n_swa, "partial checkpoint wrote dead SWA rows");
    require(compact.kv->state_pos_min_at(0, total) == total - llama_pos(n_swa),
        "compact state_pos_min_at mismatch");

    // 2. Single large pass exceeding n_swa still writes only the live n_swa window and restores identically.
    fixture big_pass(LLAMA_SWA_TYPE_STANDARD, GGML_TYPE_F32, GGML_TYPE_F32, false, kv_size, n_swa, kv_size, false);
    big_pass.decode(0, 1024, 1024, /*fit_each_pass=*/true);
    io_vector big_full, big_partial;
    big_pass.kv->state_write(big_full, 0, 0);
    big_pass.kv->state_write(big_partial, 0, PARTIAL);
    require(parse(big_full.data, false).swa.size() == n_swa, "large-pass full state wrote dead SWA rows");
    require(parse(big_partial.data, true).swa.size() == n_swa, "large-pass partial checkpoint wrote dead SWA rows");

    fixture restored(LLAMA_SWA_TYPE_STANDARD, GGML_TYPE_F32, GGML_TYPE_F32, false, kv_size, n_swa, kv_size, false);
    io_reader in(big_full.data);
    restored.kv->state_read(in, 0, 0);
    require(restored.kv->seq_pos_min(0) == 1024 - llama_pos(n_swa) && restored.kv->seq_pos_max(0) == 1023,
        "restored compact state range mismatch");
    big_pass.decode(1024, 1040, 16, /*fit_each_pass=*/true);
    restored.decode(1024, 1040, 16, /*fit_each_pass=*/true);
    io_vector after_orig, after_restored;
    big_pass.kv->state_write(after_orig, 0, 0);
    restored.kv->state_write(after_restored, 0, 0);
    require(parse(after_orig.data, false) == parse(after_restored.data, false),
        "restored compact state diverged on continued decode");

    // 3. --swa-full must still retain every SWA cell across passes and state_write().
    fixture full_swa(LLAMA_SWA_TYPE_STANDARD, GGML_TYPE_F32, GGML_TYPE_F32, false, kv_size, n_swa, kv_size, true);
    full_swa.decode(0, 1024, step, /*fit_each_pass=*/true);
    require(full_swa.kv->get_swa()->get_size() >= 1024, "swa_full must grow to retain all SWA cells");
    require(full_swa.kv->seq_pos_min(0) == 0, "swa_full overwrote earlier SWA cells");
    io_vector full_state;
    full_swa.kv->state_write(full_state, 0, 0);
    require(parse(full_state.data, false).swa.size() == 1024, "swa_full dropped SWA rows on state_write()");
    require(full_swa.kv->state_pos_min_at(0, 1024) == 0, "swa_full state_pos_min_at must remain 0");
}

// Regression test: DSA-iSWA has state_write_at_align() == 0, yet state_write() still trims dead SWA
// rows when !swa_full; state_pos_min_at() must report the serialized window start so partial
// checkpoints never advertise evicted history.
void check_dsa_iswa_state_pos_min() {
    auto run_case = [](bool swa_full) {
        constexpr uint32_t kv_size = 2048;
        constexpr uint32_t n_swa   = 256;
        constexpr uint32_t n_ub    = 1024;
        llama_model model(llama_model_default_params());
        llama_vocab vocab;
        auto & hp = model.hparams;
        hp.n_layer = 2;
        hp.n_embd = N_EMBD;
        hp.n_ctx_train = kv_size;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = hp.n_embd_head_v_full = N_EMBD;
        hp.n_embd_head_k_swa  = hp.n_embd_head_v_swa  = N_EMBD;
        hp.indexer_head_size  = N_EMBD;
        hp.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hp.n_swa = n_swa;
        hp.swa_layers.fill(0);
        hp.swa_layers[L_SWA] = 1;

        const auto filter_lid = [](int32_t il) { return il == L_FULL; };
        llama_kv_cache_dsa_iswa kv(model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false,
            /*offload*/ false, swa_full, /*unified*/ true, kv_size, /*n_seq_max*/ 1, n_ub, /*n_pad*/ 1,
            nullptr, filter_lid, nullptr);
        require(kv.state_write_at_align() == 0, "dsa-iswa must have state_write_at_align() == 0");

        std::vector<float> embd(size_t(n_ub) * N_EMBD, 0.0f);
        std::vector<llama_pos> pos(n_ub);
        std::vector<int32_t> n_seq_id(n_ub, 1);
        llama_seq_id seq0 = 0;
        std::vector<llama_seq_id *> seq_id(n_ub + 1, &seq0);
        seq_id[n_ub] = nullptr;
        std::vector<int8_t> output(n_ub, 0);
        for (uint32_t i = 0; i < n_ub; ++i) {
            pos[i] = llama_pos(i);
        }
        llama_batch batch = { int32_t(n_ub), nullptr, embd.data(), pos.data(), n_seq_id.data(), seq_id.data(), output.data() };
        llama_batch_allocr balloc(1);
        require(balloc.init(batch, vocab, &kv, N_EMBD, 1, false), "dsa-iswa batch rejected");
        require(kv.fit_cells(n_ub), "dsa-iswa fit_cells failed");
        auto mctx = kv.init_batch(balloc, n_ub, false);
        require(mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "dsa-iswa init_batch failed");
        do {
            require(mctx->apply(), "dsa-iswa apply failed");
        } while (mctx->next());

        const llama_pos expected_min = swa_full ? 0 : llama_pos(n_ub - n_swa);
        require(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == llama_pos(n_ub - 1),
            "dsa-iswa live range mismatch");
        require(kv.state_pos_min_at(0, llama_pos(n_ub)) == expected_min,
            "dsa-iswa state_pos_min_at did not match trimmed state_write()");

        io_vector partial_out;
        kv.state_write(partial_out, 0, PARTIAL);
        const auto parsed = parse(partial_out.data, true);
        require(parsed.swa.size() == (swa_full ? size_t(n_ub) : size_t(n_swa)),
            "dsa-iswa partial state row count mismatch");
        require(!parsed.swa.empty() && parsed.swa.begin()->first == expected_min,
            "dsa-iswa partial state first position mismatch");

        llama_kv_cache_dsa_iswa restored(model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false,
            /*offload*/ false, swa_full, /*unified*/ true, kv_size, /*n_seq_max*/ 1, n_ub, /*n_pad*/ 1,
            nullptr, filter_lid, nullptr);
        io_reader in(partial_out.data);
        restored.state_read(in, 0, PARTIAL);
        require(restored.seq_pos_min(0) == expected_min && restored.seq_pos_max(0) == llama_pos(n_ub - 1),
            "dsa-iswa restored partial range mismatch");
    };
    run_case(/*swa_full=*/false);
    run_case(/*swa_full=*/true);
}

bool format_matches(const fixture & target, const std::vector<uint8_t> & bytes, llama_state_seq_flags flags) {
    struct file_closer { void operator()(FILE * f) const { if (f) { std::fclose(f); } } };
    std::unique_ptr<FILE, file_closer> file(std::tmpfile());
    require(file && std::fwrite(bytes.data(), 1, bytes.size(), file.get()) == bytes.size(), "write state fixture");
    std::rewind(file.get());
    llama_state_format_reader reader(file.get(), bytes.size());
    try {
        target.kv->state_check(reader, flags);
        return reader.n_bytes() == bytes.size();
    } catch (const std::runtime_error &) {
        return false;
    }
}

void check_format() {
    fixture source, live;
    source.decode(0, 16);
    live.decode(0, 8);
    const auto before = live.save_at(8, 0);
    const fixture different_k(LLAMA_SWA_TYPE_STANDARD, GGML_TYPE_F16);
    const fixture different_v(LLAMA_SWA_TYPE_STANDARD, GGML_TYPE_F32, GGML_TYPE_F16);
    const fixture transposed(LLAMA_SWA_TYPE_STANDARD, GGML_TYPE_F32, GGML_TYPE_F32, true);
    for (const auto flags : { llama_state_seq_flags(0), PARTIAL }) {
        auto state = source.save_at(16, flags);
        require(format_matches(live, state, flags), "matching native state format");
        require(!format_matches(different_k, state, flags), "different K type");
        require(!format_matches(different_v, state, flags), "different V type");
        require(!format_matches(transposed, state, flags), "different V layout");
        require(!format_matches(live, state, flags ^ PARTIAL), "different section format");
        state.pop_back();
        require(!format_matches(live, state, flags), "truncated final tensor");
    }
    require(live.save_at(8, 0) == before, "format checks leave an occupied sequence and tensors unchanged");
}

void run() {
    check_format();
    require(fixture(LLAMA_SWA_TYPE_STANDARD).kv->state_write_at_align() == 1, "standard window: no earlier states");
    require(fixture(LLAMA_SWA_TYPE_CHUNKED).kv->state_write_at_align() == 1, "chunked window: no earlier states");
    require(fixture(LLAMA_SWA_TYPE_SYMMETRIC).kv->state_write_at_align() == 0,
        "a symmetric window reaches forward: it can have no earlier states");
    const int standard = check_states(LLAMA_SWA_TYPE_STANDARD);
    const int chunked = check_states(LLAMA_SWA_TYPE_CHUNKED);
    check_growable_swa_bound();
    check_dsa_iswa_state_pos_min();

    std::printf("KV_CACHE_ISWA_STATE_AT_OK align=PASS can_write_at=PASS earlier_states=%d chunked=%d pos_min_at=PASS "
        "restore_decode=PASS current=PASS growable_bound=PASS dsa_iswa_pos_min=PASS\n", standard, chunked);
}

} // namespace

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "KV_CACHE_ISWA_STATE_AT_FAILED: %s\n", e.what());
        return 1;
    }
}
