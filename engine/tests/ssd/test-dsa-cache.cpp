// SPDX-License-Identifier: MIT
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache-dsa.h"
#include "llama-model.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok, const char * what) {
    if (!ok) { throw std::runtime_error(what); }
}

struct state_writer final : llama_io_write_i {
    std::vector<uint8_t> data;
    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        data.insert(data.end(), bytes, bytes + size);
    }
    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        const auto pos = data.size();
        data.resize(pos + size);
        ggml_backend_tensor_get(tensor, data.data() + pos, offset, size);
    }
    size_t n_bytes() override { return data.size(); }
};

struct state_reader final : llama_io_read_i {
    explicit state_reader(const std::vector<uint8_t> & data) : data(data) {}
    const uint8_t * read(size_t size) override {
        if (size > data.size() - pos) { throw std::runtime_error("truncated checkpoint"); }
        const auto * start = data.data() + pos;
        pos += size;
        return start;
    }
    void read_to(void * dst, size_t size) override { std::memcpy(dst, read(size), size); }
    size_t n_bytes() override { return pos; }
    const std::vector<uint8_t> & data;
    size_t pos = 0;
};

void same_slots(const llama_kv_cache_dsa & mem, llama_seq_id seq) {
    require(mem.get_mla().get_size() == mem.get_indexer().get_size(), "cache capacity drift");
    require(mem.get_mla().get_cells(seq).seq_pos_get(seq) == mem.get_indexer().get_cells(seq).seq_pos_get(seq),
        "indexer did not mirror the MLA cells");
}

void append(llama_kv_cache_dsa & mem, const llama_vocab & vocab, int32_t count, bool cancel) {
    std::vector<float> embedding(count);
    llama_batch batch = {};
    batch.n_tokens = count;
    batch.embd = embedding.data();
    llama_batch_allocr allocator(1);
    require(allocator.init(batch, vocab, &mem, 1, 2, false), "invalid test batch");
    auto context = mem.init_batch(allocator, 3, false);
    require(context && context->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "could not prepare DSA batch");
    const auto previous = mem.seq_pos_max(0);
    do {
        require(context->apply_precompute(), "could not apply DSA batch");
        same_slots(mem, 0);
        if (cancel) {
            require(context->cancel_precompute() && mem.seq_pos_max(0) == previous, "DSA rollback lost the starting state");
            same_slots(mem, 0);
            return;
        }
        context->submit_precompute();
    } while (context->next());
}

size_t key_offset(const llama_kv_cache & cache, llama_seq_id seq, llama_pos position) {
    const auto & cells = cache.get_cells(seq).seq_pos_get(seq);
    auto i = cells.lower_bound({position, 0});
    require(i != cells.end() && i->first == position, "position missing from history");
    const auto * keys = cache.get_k_storage(0);
    return (cache.get_stream(seq) * cache.get_size() + i->second) * ggml_row_size(keys->type, keys->ne[0]);
}

float key_value(const llama_kv_cache & cache, llama_seq_id seq) {
    float value = 0;
    ggml_backend_tensor_get(cache.get_k_storage(0), &value, key_offset(cache, seq, 1), sizeof(value));
    return value;
}

struct scratch_dir {
    std::filesystem::path path = std::filesystem::temp_directory_path() / ("inferssd-dsa-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    scratch_dir() { require(std::filesystem::create_directory(path), "could not create spill fixture directory"); }
    ~scratch_dir() { std::error_code ignored; std::filesystem::remove_all(path, ignored); }
};

void run_windowed() {
    llama_model model(llama_model_default_params());
    auto & params = model.hparams;
    params.n_layer = 3;
    params.n_head_kv_arr.fill(1);
    params.n_embd_head_k_full = 96;
    params.n_embd_head_v_full = 64;
    params.n_embd_head_k_swa = 96;
    params.n_embd_head_v_swa = 64;
    params.n_embd_head_k_mla_impl = 96;
    params.n_embd_head_v_mla_impl = 64;
    params.indexer_head_size = 64;
    params.n_swa = 4;
    params.swa_type = LLAMA_SWA_TYPE_STANDARD;
    params.swa_layers[1] = true;
    llama_kv_cache_dsa mem(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true, 1024, 2, 32,
        {}, 64, [](int32_t layer) { return layer == 0; }, true, {}, llama_kv_cache_dsa::sliding_window{8, false});
    const auto * swa = mem.get_swa();
    require(swa && swa->get_size_max() == 256, "sliding cache did not use its bounded capacity");
    require(mem.get_mla().get_layer_ids() == std::vector<uint32_t>({0, 2}) &&
            mem.get_indexer().get_layer_ids() == std::vector<uint32_t>({0}) &&
            swa->get_layer_ids() == std::vector<uint32_t>({1}), "the three caches own the wrong layers");

    append(mem, model.vocab, 8, false);
    append(mem, model.vocab, 2, true);
    require(swa->seq_pos_max(0) == 7 && mem.get_mla().seq_pos_max(0) == 7, "rollback split the sparse and window states");
    require(mem.state_can_write_at(0, 5) && mem.state_pos_min_at(0, 5) == 1, "the earlier window is unavailable");
    state_writer full;
    mem.state_write_at(full, 0, 0, 5);
    state_reader saved(full.data);
    mem.state_read(saved, 1, 0);
    same_slots(mem, 1);
    require(saved.n_bytes() == full.data.size() && mem.get_mla().seq_pos_max(1) == 4 &&
            swa->seq_pos_min(1) == 1 && swa->seq_pos_max(1) == 4, "restoring the three caches lost an earlier prefix");

    const auto partial_flag = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    state_writer partial;
    mem.state_write_at(partial, 0, partial_flag, 5);
    state_reader window(partial.data);
    mem.state_read(window, 1, partial_flag);
    require(partial.data.size() < full.data.size() && window.n_bytes() == partial.data.size() &&
            mem.get_mla().seq_pos_max(1) == 4 && swa->seq_pos_min(1) == 1, "partial checkpoint did not restore only the window");
    partial.data.pop_back();
    state_reader truncated(partial.data);
    bool rejected = false;
    try { mem.state_read(truncated, 1, partial_flag); } catch (const std::runtime_error &) { rejected = true; }
    require(rejected && mem.get_mla().seq_pos_max(1) == 4 && swa->seq_pos_max(1) == -1,
            "a corrupt partial checkpoint changed a full sparse history");
    same_slots(mem, 1);
    require(mem.seq_rm(0, 0, -1) && mem.seq_pos_max(0) == -1 &&
            mem.get_mla().seq_pos_max(0) == -1 && mem.get_indexer().seq_pos_max(0) == -1,
            "clearing a server slot must remove all three histories");
    append(mem, model.vocab, 4, false);
    require(mem.seq_pos_max(0) == 3, "a new prompt did not start from position zero");
    std::puts("DSA sliding cache: layer assignment, shared indexer, window rollback and full/partial checkpoints passed");
}

void run() {
    ggml_backend_load_all();
    llama_model model(llama_model_default_params());
    auto & params = model.hparams;
    params.n_layer = 2;
    params.nextn_predict_layers = 1;
    params.n_head_kv_arr.fill(1);
    params.n_embd_head_k_full = 96;
    params.n_embd_head_v_full = 64;
    params.n_embd_head_k_mla_impl = 96;
    params.n_embd_head_v_mla_impl = 64;
    params.indexer_head_size = 64;
    scratch_dir scratch;
    llama_kv_cache_dsa mem(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true, 256, 2, 32,
        [](int32_t layer) { return layer < 2; }, 64);
    require(mem.get_seq_rm_tail() == llama_seq_rm_tail::partial && !mem.get_can_shift(), "incorrect sequence capability");
    require(mem.get_mla().get_layer_ids() == std::vector<uint32_t>({0, 1}) &&
            mem.get_indexer().get_layer_ids() == std::vector<uint32_t>({0, 1}), "NextN appeared in sparse histories");
    auto * mla_k = mem.get_mla().get_k_storage(0);
    auto * idx_k = mem.get_indexer().get_k_storage(0);
    require(mla_k != idx_k && mla_k->ne[0] == 96 && idx_k->ne[0] == 64, "indexer used the MLA storage or dimensions");

    append(mem, model.vocab, 6, false);
    append(mem, model.vocab, 3, true);
    require(mem.seq_pos_max(0) == 5, "batch and rollback did not preserve expected positions");
    const float mla_value = 13.5f, idx_value = -5.25f;
    ggml_backend_tensor_set(mla_k, &mla_value, key_offset(mem.get_mla(), 0, 1), sizeof(mla_value));
    ggml_backend_tensor_set(idx_k, &idx_value, key_offset(mem.get_indexer(), 0, 1), sizeof(idx_value));
    state_writer prefix;
    mem.state_write_at(prefix, 0, 0, 3);
    state_reader restore(prefix.data);
    mem.state_read(restore, 1, 0);
    same_slots(mem, 0);
    same_slots(mem, 1);
    require(mem.seq_pos_max(1) == 2 && restore.n_bytes() == prefix.data.size() &&
        key_value(mem.get_mla(), 1) == mla_value && key_value(mem.get_indexer(), 1) == idx_value,
        "restored prefix missed one of the key payloads");
    require(mem.seq_rm(0, 3, -1) && mem.seq_pos_max(0) == 2, "could not remove a partial DSA tail");
    same_slots(mem, 0);
    require(mem.seq_pos_max(1) == 2, "tail removal touched the second sequence");

    prefix.data.pop_back();
    state_reader bad(prefix.data);
    bool rejected = false;
    try { mem.state_read(bad, 0, 0); } catch (const std::runtime_error &) { rejected = true; }
    require(rejected && mem.seq_pos_max(0) == -1 && mem.seq_pos_max(1) == 2, "partial restore left half a DSA sequence");
    same_slots(mem, 0);
    same_slots(mem, 1);

    require(mem.get_can_grow() && mem.can_spill(), "CPU DSA storage must support growth and spill");
    unsigned admissions = 0;
    mem.set_commit([&](size_t, size_t, bool restoring, const std::function<bool()> & allocate) {
        require(!restoring, "growth must not be charged as a restored allocation");
        return ++admissions == 1 && allocate();
    });
    require(!mem.reserve_cells(96) && admissions == 2 && mem.get_mla().get_size() == 64,
        "refusal of indexer growth did not roll back MLA");
    same_slots(mem, 1);
    mem.set_commit({});
    unsigned spills = 0, restores = 0;
    require(mem.set_kv_spill(scratch.path.string(), 64, [&](bool spill) { ++(spill ? spills : restores); }) &&
        mem.reserve_cells(96) && spills == 2, "both histories must spill at the shared boundary");
    same_slots(mem, 1);
    require(key_value(mem.get_mla(), 1) == mla_value && key_value(mem.get_indexer(), 1) == idx_value,
        "spill lost one of the independent tensor values");
    require(mem.fit_cells(0) && restores == 2 && mem.get_mla().get_size() == 64,
        "returning to the resident boundary did not restore both histories");
    same_slots(mem, 1);
    require(key_value(mem.get_mla(), 1) == mla_value && key_value(mem.get_indexer(), 1) == idx_value,
        "return to resident storage lost one of the independent tensor values");
    std::puts("DSA cache: mirrored growth, spill/restore, precompute rollback, partial tail, and checkpoint payloads passed");
    run_windowed();
}
} // namespace

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "DSA cache: %s\n", error.what());
        return 1;
    }
}
