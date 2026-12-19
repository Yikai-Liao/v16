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

inline constexpr size_t MAX_SYM_BYTES = 16u << 20;
inline constexpr size_t MAX_SYM_RECS  = 65536u;
inline constexpr size_t REC_BYTES     = MAX_SYM_RECS * sizeof(v16_sym_record);

struct sym_state {
    std::mutex      mu;
    uint8_t*        arena{nullptr};
    v16_sym_record* records{nullptr};
    size_t          used{0};
    size_t          count{0};
    size_t          live_count{0};

    bool ensure_mapped() noexcept {
        if (arena) return true;
        constexpr int fl = MAP_PRIVATE | MAP_ANONYMOUS;
        void* m = ::mmap(nullptr, MAX_SYM_BYTES + REC_BYTES, PROT_READ | PROT_WRITE, fl, -1, 0);
        if (m == MAP_FAILED) return false;
        records = static_cast<v16_sym_record*>(m);
        arena   = static_cast<uint8_t*>(m) + REC_BYTES;
        return true;
    }

    void recycle() noexcept {
        if (!live_count && !profile_quarantine_active()) {
            used  = 0u;
            count = 0u;
        }
    }

    void* alloc(size_t bytes, size_t align) noexcept {
        if (!bytes || !ensure_mapped()) return nullptr;
        auto fit = [&]() noexcept {
            const size_t off = (used + align - 1u) & ~(align - 1u);
            return (off <= MAX_SYM_BYTES && bytes <= MAX_SYM_BYTES - off) ? off : SIZE_MAX;
        };
        size_t off = fit();
        if (off == SIZE_MAX) {
            recycle();
            off = fit();
            if (off == SIZE_MAX) return nullptr;
        }
        used = off + bytes;
        return arena + off;
    }

    const char* intern(std::string_view sv) noexcept {
        auto* dst = static_cast<char*>(alloc(sv.size() + 1u, 1u));
        if (!dst) return "";
        if (!sv.empty()) std::memcpy(dst, sv.data(), sv.size());
        dst[sv.size()] = '\0';
        return dst;
    }

    template<typename T>
    T* dup(std::span<const T> sp) noexcept {
        if (sp.empty()) return nullptr;
        auto* dst = static_cast<T*>(alloc(sp.size_bytes(), alignof(T)));
        if (dst) std::memcpy(dst, sp.data(), sp.size_bytes());
        return dst;
    }
};

sym_state& get_sym() noexcept {
    static sym_state st;
    return st;
}

void ensure_fork() noexcept {
#if defined(__APPLE__) || defined(__linux__)
    static std::once_flag once;
    auto                  lk = +[] { get_sym().mu.lock(); };
    auto                  ul = +[] { get_sym().mu.unlock(); };
    std::call_once(once, [&] {
        (void)get_sym();
        ::pthread_atfork(lk, ul, ul);
    });
#endif
}

}   // namespace

/// Read process monotonic clock in nanoseconds.
uint64_t clock_monotonic_ns() noexcept {
    struct timespec ts{};
    return ::clock_gettime(CLOCK_MONOTONIC, &ts) == 0 ?
               uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec) :
               0ULL;
}

/// Pre-map symbol record table and string arena for zero-malloc compilation paths.
void warm_sym_arena() noexcept {
    ensure_fork();
    auto&           st = get_sym();
    std::lock_guard lk(st.mu);
    (void)st.ensure_mapped();
}

/// Register one JIT code symbol record and return its 1-based handle.
uint32_t register_sym_record(uint64_t s_pc, uint64_t e_pc, const code_entry_spec& d) noexcept {
    if (!s_pc || e_pc <= s_pc) return 0u;
    ensure_fork();
    auto&           st = get_sym();
    std::lock_guard lk(st.mu);
    if (!st.ensure_mapped()) return 0u;
    if (st.count >= MAX_SYM_RECS) st.recycle();
    if (st.count >= MAX_SYM_RECS) return 0u;
    auto* pcl = st.dup<v16_pc_loc>(d.pc_locs);
    auto* prl = st.dup<v16_prim_loc>(d.prim_locs);
    if ((!d.pc_locs.empty() && !pcl) || (!d.prim_locs.empty() && !prl)) return 0u;
    const char*    qn  = st.intern(d.symbol_name);
    const char*    fn  = st.intern(d.filename);
    const uint32_t npc = pcl ? uint32_t(d.pc_locs.size()) : 0u;
    const uint32_t npr = prl ? uint32_t(d.prim_locs.size()) : 0u;
    st.records[st.count++]
        = {s_pc,
           e_pc,
           clock_monotonic_ns(),
           0,
           qn,
           fn,
           pcl,
           prl,
           npc,
           npr,
           d.epilogue_offset,
           d.prologue_bytes,
           d.epilogue_bytes};
    ++st.live_count;
    return uint32_t(st.count);
}

/// Stamp unload timestamp onto a 1-based symbol record when its unit retires.
void mark_sym_unloaded(uint32_t id) noexcept {
    if (!id) return;
    ensure_fork();
    auto&           st = get_sym();
    std::lock_guard lk(st.mu);
    if (const size_t i = id - 1u; i < st.count && !st.records[i].unload_mono_ns) {
        const uint64_t ts            = clock_monotonic_ns();
        st.records[i].unload_mono_ns = ts ? ts : 1u;
        if (st.live_count) --st.live_count;
    }
}

}   // namespace v16::substrate

/// Copy up to max_count registered JIT symbol records into out_buf (or return total when null).
extern "C" size_t v16_copy_sym_records(v16_sym_record* out_buf, size_t max_count) {
    v16::substrate::ensure_fork();
    auto&           st = v16::substrate::get_sym();
    std::lock_guard lk(st.mu);
    if (!out_buf || !max_count) return st.count;
    const size_t n = std::min(st.count, max_count);
    if (n) std::memcpy(out_buf, st.records, n * sizeof(v16_sym_record));
    return n;
}
