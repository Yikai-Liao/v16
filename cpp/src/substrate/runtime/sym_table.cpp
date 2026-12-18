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
    size_t          used{0}, count{0}, live_count{0};

    bool ensure_mapped() noexcept {
        if (arena) return true;
        void* mem = ::mmap(
            nullptr,
            MAX_SYM_BYTES + REC_BYTES,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0
        );
        if (mem == MAP_FAILED) return false;
        records = static_cast<v16_sym_record*>(mem);
        arena   = static_cast<uint8_t*>(mem) + REC_BYTES;
        return true;
    }

    void recycle() noexcept {
        if (!live_count && !profile_quarantine_active()) used = count = 0u;
    }

    void* alloc(size_t bytes, size_t align) noexcept {
        if (!bytes || !ensure_mapped()) return nullptr;
        size_t off = (used + align - 1u) & ~(align - 1u);
        if (off > MAX_SYM_BYTES || bytes > MAX_SYM_BYTES - off) {
            recycle();
            off = (used + align - 1u) & ~(align - 1u);
            if (off > MAX_SYM_BYTES || bytes > MAX_SYM_BYTES - off) return nullptr;
        }
        return used = off + bytes, arena + off;
    }

    const char* intern(std::string_view sv) noexcept {
        auto* dst = static_cast<char*>(alloc(sv.size() + 1u, 1u));
        if (!dst) return "";
        if (!sv.empty()) std::memcpy(dst, sv.data(), sv.size());
        return dst[sv.size()] = '\0', dst;
    }

    template<typename T>
    T* dup_span(std::span<const T> sp) noexcept {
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
    std::call_once(once, [] {
        (void)get_sym();
        ::pthread_atfork(
            +[] { get_sym().mu.lock(); },
            +[] { get_sym().mu.unlock(); },
            +[] { get_sym().mu.unlock(); }
        );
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
uint32_t register_sym_record(const sym_reg_desc& d) noexcept {
    if (!d.start_pc || d.end_pc <= d.start_pc) return 0u;
    ensure_fork();
    auto&           st = get_sym();
    std::lock_guard lk(st.mu);
    if (!st.ensure_mapped()) return 0u;
    if (st.count >= MAX_SYM_RECS) {
        st.recycle();
        if (st.count >= MAX_SYM_RECS) return 0u;
    }
    auto* pcl = st.dup_span<v16_pc_loc>(d.pc_locs);
    auto* prl = st.dup_span<v16_prim_loc>(d.prim_locs);
    if ((!d.pc_locs.empty() && !pcl) || (!d.prim_locs.empty() && !prl)) return 0u;
    const uint32_t npc = pcl ? uint32_t(d.pc_locs.size()) : 0u;
    const uint32_t npr = prl ? uint32_t(d.prim_locs.size()) : 0u;
    st.records[st.count++]
        = {d.start_pc,
           d.end_pc,
           clock_monotonic_ns(),
           0,
           st.intern(d.qualname),
           st.intern(d.filename),
           pcl,
           prl,
           npc,
           npr,
           d.epilogue_offset,
           d.prologue_bytes,
           d.epilogue_bytes};
    return ++st.live_count, uint32_t(st.count);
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
