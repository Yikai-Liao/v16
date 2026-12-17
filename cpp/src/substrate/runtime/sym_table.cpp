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

inline constexpr size_t SYM_CHUNK_BYTES = 256u << 10;
inline constexpr size_t MAX_SYM_BYTES   = 16u << 20;
inline constexpr size_t INIT_SYM_CAP    = 4096u;
inline constexpr size_t MAX_SYM_RECS    = 65536u;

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

    void recycle() noexcept {
        if (live_count != 0u || profile_quarantine_active()) return;
        while (head && head->next) {
            sym_chunk* v = head;
            head         = v->next;
            if (mapped_bytes >= v->map_bytes) mapped_bytes -= v->map_bytes;
            (void)::munmap(v, v->map_bytes);
        }
        if (head) head->used = 0u;
        count = 0u;
    }

    void* alloc(size_t bytes, size_t align) noexcept {
        if (bytes == 0u) return nullptr;
        auto try_head = [&]() noexcept -> void* {
            if (!head) return nullptr;
            const size_t a = (head->used + align - 1u) & ~(align - 1u);
            if (a > head->cap || bytes > head->cap - a) return nullptr;
            head->used = a + bytes;
            return head->base + a;
        };
        if (void* p = try_head()) return p;
        const size_t mbytes = std::max<size_t>(SYM_CHUNK_BYTES, sizeof(sym_chunk) + align + bytes);
        if (mapped_bytes + mbytes > MAX_SYM_BYTES) {
            recycle();
            if (void* p = try_head()) return p;
            if (mapped_bytes + mbytes > MAX_SYM_BYTES) return nullptr;
        }
        void* mem
            = ::mmap(nullptr, mbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return nullptr;
        mapped_bytes += mbytes;
        auto* c          = static_cast<sym_chunk*>(mem);
        c->next          = head;
        c->base          = static_cast<uint8_t*>(mem) + sizeof(sym_chunk);
        c->cap           = mbytes - sizeof(sym_chunk);
        c->map_bytes     = mbytes;
        const auto   raw = reinterpret_cast<uintptr_t>(c->base);
        const size_t pad = ((raw + align - 1u) & ~(align - 1u)) - raw;
        c->used          = pad + bytes;
        head             = c;
        return c->base + pad;
    }

    const char* intern(std::string_view sv) noexcept {
        auto* dst = static_cast<char*>(alloc(sv.size() + 1u, 1u));
        if (!dst) return "";
        if (!sv.empty()) std::memcpy(dst, sv.data(), sv.size());
        dst[sv.size()] = '\0';
        return dst;
    }

    template<typename T>
    T* dup_span(std::span<const T> sp) noexcept {
        if (sp.empty()) return nullptr;
        auto* dst = static_cast<T*>(alloc(sp.size_bytes(), alignof(T)));
        if (dst) std::memcpy(dst, sp.data(), sp.size_bytes());
        return dst;
    }

    bool ensure_cap() noexcept {
        if (count >= MAX_SYM_RECS) {
            recycle();
            if (count >= MAX_SYM_RECS) return false;
        }
        if (count < cap) return true;
        const size_t ncap = std::min<size_t>(cap == 0u ? INIT_SYM_CAP : cap * 2u, MAX_SYM_RECS);
        if (ncap <= cap) return false;
        void* mem = ::mmap(
            nullptr,
            ncap * sizeof(v16_sym_record),
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0
        );
        if (mem == MAP_FAILED) return false;
        auto* nbuf = static_cast<v16_sym_record*>(mem);
        if (records && count > 0u) std::memcpy(nbuf, records, count * sizeof(v16_sym_record));
        if (records && cap > 0u) (void)::munmap(records, cap * sizeof(v16_sym_record));
        records = nbuf;
        cap     = ncap;
        return true;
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

uint64_t clock_monotonic_ns() noexcept {
    struct timespec ts{};
    return ::clock_gettime(CLOCK_MONOTONIC, &ts) == 0 ?
               uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec) :
               0ULL;
}

void warm_sym_arena() noexcept {
    ensure_fork();
    auto&                       st = get_sym();
    std::lock_guard<std::mutex> lk(st.mu);
    (void)st.ensure_cap();
    (void)st.alloc(64u, 8u);
}

uint32_t register_sym_record(const sym_reg_desc& d) noexcept {
    if (d.start_pc == 0 || d.end_pc <= d.start_pc) return 0;
    ensure_fork();
    auto&                       st = get_sym();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_cap()) return 0;
    auto* pcl = st.dup_span<v16_pc_loc>(d.pc_locs);
    if (!d.pc_locs.empty() && !pcl) return 0;
    auto* prl = st.dup_span<v16_prim_loc>(d.prim_locs);
    if (!d.prim_locs.empty() && !prl) return 0;
    st.records[st.count++]
        = {d.start_pc,
           d.end_pc,
           clock_monotonic_ns(),
           0,
           st.intern(d.qualname),
           st.intern(d.filename),
           pcl,
           prl,
           pcl ? uint32_t(d.pc_locs.size()) : 0u,
           prl ? uint32_t(d.prim_locs.size()) : 0u,
           d.epilogue_offset,
           d.prologue_bytes,
           d.epilogue_bytes};
    ++st.live_count;
    return static_cast<uint32_t>(st.count);
}

void mark_sym_unloaded(uint32_t id) noexcept {
    if (id == 0u) return;
    ensure_fork();
    auto&                       st = get_sym();
    std::lock_guard<std::mutex> lk(st.mu);
    if (const size_t i = id - 1u; i < st.count && st.records[i].unload_mono_ns == 0) {
        const uint64_t ts            = clock_monotonic_ns();
        st.records[i].unload_mono_ns = ts ? ts : 1u;
        if (st.live_count > 0u) --st.live_count;
    }
}

}   // namespace v16::substrate

extern "C" size_t v16_copy_sym_records(v16_sym_record* out_buf, size_t max_count) {
    v16::substrate::ensure_fork();
    auto&                       st = v16::substrate::get_sym();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!out_buf || max_count == 0u) return st.count;
    const size_t n = std::min<size_t>(st.count, max_count);
    if (n > 0u) std::memcpy(out_buf, st.records, n * sizeof(v16_sym_record));
    return n;
}
