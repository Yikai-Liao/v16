// SPDX-License-Identifier: MIT
#include "substrate/runtime/code_pool.hpp"

#include <algorithm>
#include <cstring>
#include <ctime>
#include <mutex>
#include <sys/mman.h>

#if defined(__APPLE__) || defined(__linux__)
#include <pthread.h>
#endif

namespace v16::substrate {

namespace {

inline constexpr size_t SYM_ARENA_CHUNK_BYTES = 256u << 10;
inline constexpr size_t MAX_SYM_ARENA_BYTES   = 16u << 20;
inline constexpr size_t INITIAL_SYM_CAP       = 4096u;
inline constexpr size_t MAX_SYM_RECORDS       = 65536u;

struct sym_chunk {
    sym_chunk* next{nullptr};
    size_t     used{0};
    size_t     cap{0};
    size_t     map_bytes{0};
    uint8_t*   base{nullptr};
};

struct sym_state {
    std::mutex      mu;
    sym_chunk*      head{nullptr};
    v16_sym_record* records{nullptr};
    size_t          count{0};
    size_t          live_count{0};
    size_t          cap{0};
    size_t          mapped_bytes{0};

    void recycle_unloaded_locked() noexcept {
        if (live_count != 0u || profile_quarantine_active()) return;
        while (head && head->next) {
            sym_chunk* victim = head;
            head = victim->next;
            if (mapped_bytes >= victim->map_bytes) mapped_bytes -= victim->map_bytes;
            (void)::munmap(victim, victim->map_bytes);
        }
        if (head) head->used = 0u;
        count = 0u;
    }

    void* alloc_bytes_locked(size_t bytes, size_t align) noexcept {
        if (bytes == 0) return nullptr;
        if (head) {
            const size_t aligned = (head->used + align - 1u) & ~(align - 1u);
            if (aligned <= head->cap && bytes <= head->cap - aligned) {
                head->used = aligned + bytes;
                return head->base + aligned;
            }
        }
        const size_t map_bytes =
            std::max<size_t>(SYM_ARENA_CHUNK_BYTES, sizeof(sym_chunk) + align + bytes);
        if (mapped_bytes + map_bytes > MAX_SYM_ARENA_BYTES) {
            recycle_unloaded_locked();
            if (head) {
                const size_t aligned = (head->used + align - 1u) & ~(align - 1u);
                if (aligned <= head->cap && bytes <= head->cap - aligned) {
                    head->used = aligned + bytes;
                    return head->base + aligned;
                }
            }
            if (mapped_bytes + map_bytes > MAX_SYM_ARENA_BYTES) return nullptr;
        }
        void* mem = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return nullptr;
        mapped_bytes += map_bytes;
        auto* chunk     = static_cast<sym_chunk*>(mem);
        chunk->next     = head;
        chunk->base     = static_cast<uint8_t*>(mem) + sizeof(sym_chunk);
        chunk->cap      = map_bytes - sizeof(sym_chunk);
        chunk->map_bytes = map_bytes;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(chunk->base);
        const size_t pad = ((raw + align - 1u) & ~(align - 1u)) - raw;
        chunk->used = pad + bytes;
        head = chunk;
        return chunk->base + pad;
    }

    const char* intern_cstr_locked(std::string_view sv) noexcept {
        char* dst = static_cast<char*>(alloc_bytes_locked(sv.size() + 1u, 1u));
        if (!dst) return "";
        if (!sv.empty()) std::memcpy(dst, sv.data(), sv.size());
        dst[sv.size()] = '\0';
        return dst;
    }

    bool ensure_record_cap_locked() noexcept {
        if (count >= MAX_SYM_RECORDS) {
            recycle_unloaded_locked();
            if (count >= MAX_SYM_RECORDS) return false;
        }
        if (count < cap) return true;
        const size_t next_cap =
            std::min<size_t>((cap == 0) ? INITIAL_SYM_CAP : (cap * 2u), MAX_SYM_RECORDS);
        if (next_cap <= cap) return false;
        const size_t map_bytes = next_cap * sizeof(v16_sym_record);
        void* mem = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return false;
        auto* next_buf = static_cast<v16_sym_record*>(mem);
        if (records && count > 0) {
            std::memcpy(next_buf, records, count * sizeof(v16_sym_record));
            (void)::munmap(records, cap * sizeof(v16_sym_record));
        } else if (records && cap > 0) {
            (void)::munmap(records, cap * sizeof(v16_sym_record));
        }
        records = next_buf;
        cap = next_cap;
        return true;
    }
};

sym_state& get_sym_state() noexcept {
    static sym_state st;
    return st;
}

#if defined(__APPLE__) || defined(__linux__)
void ensure_sym_fork_guards() noexcept {
    static std::once_flag once;
    std::call_once(once, []() {
        (void)get_sym_state();
        ::pthread_atfork(
            +[]() { get_sym_state().mu.lock(); },
            +[]() { get_sym_state().mu.unlock(); },
            +[]() { get_sym_state().mu.unlock(); });
    });
}
#endif

} // namespace

uint64_t clock_monotonic_ns() noexcept {
    struct timespec ts{};
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
}

void warm_sym_arena() noexcept {
#if defined(__APPLE__) || defined(__linux__)
    ensure_sym_fork_guards();
#endif
    auto& st = get_sym_state();
    std::lock_guard<std::mutex> lk(st.mu);
    (void)st.ensure_record_cap_locked();
    (void)st.alloc_bytes_locked(64u, 8u);
}

uint32_t register_sym_record(const sym_reg_desc& desc) noexcept {
    if (desc.start_pc == 0 || desc.end_pc <= desc.start_pc) return 0;
#if defined(__APPLE__) || defined(__linux__)
    ensure_sym_fork_guards();
#endif
    auto& st = get_sym_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_record_cap_locked()) return 0;

    v16_pc_loc* pc_copy = nullptr;
    if (!desc.pc_locs.empty()) {
        const size_t bytes = desc.pc_locs.size() * sizeof(v16_pc_loc);
        pc_copy = static_cast<v16_pc_loc*>(st.alloc_bytes_locked(bytes, alignof(v16_pc_loc)));
        if (!pc_copy) return 0;
        std::memcpy(pc_copy, desc.pc_locs.data(), bytes);
    }

    v16_prim_loc* prim_copy = nullptr;
    if (!desc.prim_locs.empty()) {
        const size_t bytes = desc.prim_locs.size() * sizeof(v16_prim_loc);
        prim_copy =
            static_cast<v16_prim_loc*>(st.alloc_bytes_locked(bytes, alignof(v16_prim_loc)));
        if (!prim_copy) return 0;
        std::memcpy(prim_copy, desc.prim_locs.data(), bytes);
    }

    v16_sym_record rec{};
    rec.start_pc        = desc.start_pc;
    rec.end_pc          = desc.end_pc;
    rec.load_mono_ns    = clock_monotonic_ns();
    rec.unload_mono_ns  = 0;
    rec.qualname        = st.intern_cstr_locked(desc.qualname);
    rec.filename        = st.intern_cstr_locked(desc.filename);
    rec.pc_locs         = pc_copy;
    rec.prim_locs       = prim_copy;
    rec.pc_loc_count    = pc_copy ? static_cast<uint32_t>(desc.pc_locs.size()) : 0u;
    rec.prim_loc_count  = prim_copy ? static_cast<uint32_t>(desc.prim_locs.size()) : 0u;
    rec.epilogue_offset = desc.epilogue_offset;
    rec.prologue_bytes  = desc.prologue_bytes;
    rec.epilogue_bytes  = desc.epilogue_bytes;

    st.records[st.count] = rec;
    ++st.count;
    ++st.live_count;
    return static_cast<uint32_t>(st.count); // 1-based sym_record_id (0 = unregistered)
}

void mark_sym_unloaded(uint32_t sym_record_id) noexcept {
    if (sym_record_id == 0) return;
#if defined(__APPLE__) || defined(__linux__)
    ensure_sym_fork_guards();
#endif
    auto& st = get_sym_state();
    std::lock_guard<std::mutex> lk(st.mu);
    const size_t idx = static_cast<size_t>(sym_record_id - 1u);
    if (idx < st.count && st.records[idx].unload_mono_ns == 0) {
        const uint64_t ts = clock_monotonic_ns();
        st.records[idx].unload_mono_ns = (ts != 0u) ? ts : 1u;
        if (st.live_count > 0u) --st.live_count;
    }
}

} // namespace v16::substrate

extern "C" size_t v16_copy_sym_records(v16_sym_record* out_buf, size_t max_count) {
#if defined(__APPLE__) || defined(__linux__)
    v16::substrate::ensure_sym_fork_guards();
#endif
    auto& st = v16::substrate::get_sym_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!out_buf || max_count == 0) return st.count;
    const size_t n = std::min<size_t>(st.count, max_count);
    if (n > 0) std::memcpy(out_buf, st.records, n * sizeof(v16_sym_record));
    return n;
}
