// SPDX-License-Identifier: MIT
#include "substrate/runtime/code_pool.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <new>
#include <utility>

#include "substrate/prim/ir.hpp"

#if defined(__APPLE__) || defined(__linux__)
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__APPLE__) && defined(__aarch64__)
#include <libkern/OSCacheControl.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#endif

extern "C" void __register_frame(const void* fde_or_section);
extern "C" void __deregister_frame(const void* fde_or_section);

namespace v16::substrate {
namespace {

inline constexpr uint32_t SUBPAGES_PER_SLAB = CODE_SLAB_BYTES / CODE_SUBPAGE_BYTES;
inline constexpr size_t   UNIT_BATCH        = 256u;
inline constexpr uint32_t INVALID_SUBPAGE   = 0xFFFFFFFFu;

constexpr size_t   align_up(size_t v, size_t a) noexcept { return (v + a - 1u) & ~(a - 1u); }
constexpr uint32_t base_used(uint32_t idx) noexcept { return idx ? 0u : SLAB_TRAMPOLINE_BYTES; }

size_t host_page_size() noexcept {
#if defined(__APPLE__) || defined(__linux__)
    static const size_t ps = [] {
        const long r = ::sysconf(_SC_PAGESIZE);
        return r > 0 ? size_t(r) : size_t{4096};
    }();
    return ps;
#else
    return 4096u;
#endif
}

void* mmap_anon(size_t bytes, int prot = PROT_READ | PROT_WRITE, int extra = 0) noexcept {
    void* p = ::mmap(nullptr, bytes, prot, MAP_PRIVATE | MAP_ANONYMOUS | extra, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}

void flush_icache(void* addr, size_t bytes) noexcept {
    if (!bytes) return;
#if defined(__APPLE__) && defined(__aarch64__)
    ::sys_icache_invalidate(addr, bytes);
#elif defined(__GNUC__) || defined(__clang__)
    auto* p = static_cast<char*>(addr);
    __builtin___clear_cache(p, p + bytes);
#endif
}

struct alignas(8) eh_frame_record {
    uint32_t cie_len{20};
    uint32_t cie_id{0};
    uint8_t  cie_body[16]{};
    uint32_t fde_len{28};
    uint32_t cie_ptr{28};
    uint64_t pc_begin{0};
    uint64_t pc_range{0};
    uint8_t  fde_tail[8]{};
    uint32_t terminator{0};
};
static_assert(sizeof(eh_frame_record) == 64);

const void* eh_register_handle(const eh_frame_record& rec) noexcept {
#if defined(__APPLE__)
    return &rec.fde_len;
#else
    return &rec.cie_len;
#endif
}

struct code_slab;
struct code_subpage {
    code_slab*    owner{nullptr};
    code_subpage* next_link{nullptr};
    uint32_t      idx{0};
    uint32_t      used{0};
    uint32_t      live_allocs{0};
    bool          in_freelist{false};
    bool          in_prof_quarantine{false};
    bool          poisoned{false};
};

struct code_slab {
    eh_frame_record eh_frame{};
    uint8_t*        rx_base{nullptr};
    size_t          cap{0};
    pid_t           owner_pid{0};
    int             memfd{-1};
    uint16_t        slab_idx{0};
    bool            eh_registered{false};
    bool            custom_trampoline{false};
    uint32_t        total_live_allocs{0};
    uint32_t        trampoline_live_units{0};
    uint32_t        quarantined_subpages{0};
    std::mutex      rw_mu{};
    code_slab*      next_slab{nullptr};
    code_subpage    subpages[SUBPAGES_PER_SLAB]{};
};

struct unit_slot {
    compiled_unit unit{};
    unit_slot*    next_free{nullptr};
    code_slab*    slab{nullptr};
    uint32_t      subpage_idx{INVALID_SUBPAGE};
    uint32_t      alloc_offset{0};
    uint32_t      alloc_bytes{0};
    bool          uses_slab_trampoline{false};

    void clear_alloc() noexcept {
        uses_slab_trampoline = false;
        slab                 = nullptr;
        subpage_idx          = INVALID_SUBPAGE;
        alloc_offset         = 0u;
        alloc_bytes          = 0u;
    }
};
static_assert(std::is_standard_layout_v<compiled_unit> && std::is_standard_layout_v<unit_slot>);

/// Reconstruct deopt spill frame from saved register dump and invoke host spill callback.
extern "C" void v16_run_deopt_spill_trampoline(
    const uint8_t* meta_ptr, uint32_t plan_idx, const uint64_t* reg_dump, const uint8_t* frame_base
) noexcept {
    if (!meta_ptr || !reg_dump || !frame_base) return;
    deopt_meta_header hdr{};
    std::memcpy(&hdr, meta_ptr, sizeof(hdr));
    if (!hdr.spill_fn_addr || plan_idx >= hdr.site_count) return;

    const uint8_t*  sbase = meta_ptr + sizeof(deopt_meta_header);
    deopt_meta_site site{};
    std::memcpy(&site, sbase + size_t(plan_idx) * sizeof(site), sizeof(site));
    const uint8_t* bbase = sbase + size_t(hdr.site_count) * sizeof(deopt_meta_site);

    v16_val_slot stk_slots[256]{};
    const size_t mapped
        = site.spill_len > 256u ?
              align_up(size_t(site.spill_len) * sizeof(v16_val_slot), host_page_size()) :
              0u;
    v16_val_slot* live = mapped ? static_cast<v16_val_slot*>(mmap_anon(mapped)) : stk_slots;
    if (!live) return;

    const bool   x64  = hdr.is_x86_64 != 0u;
    const size_t foff = x64 ? 16u : 32u;
    for (uint16_t i = 0u; i < site.binding_count; ++i) {
        deopt_meta_binding mb{};
        std::memcpy(&mb, bbase + (size_t(site.binding_offset) + i) * sizeof(mb), sizeof(mb));
        if (mb.slot_idx >= site.spill_len) continue;
        uint64_t bits = mb.imm_bits;
        switch (deopt_loc_kind(mb.loc_kind)) {
        case deopt_loc_kind::gpr: bits = reg_dump[uint32_t(mb.byte_off) & 31u]; break;
        case deopt_loc_kind::fpr: bits = reg_dump[foff + (uint32_t(mb.byte_off) & 31u)]; break;
        case deopt_loc_kind::spill_slot: {
            const int32_t d = hdr.spill_bias + mb.byte_off;
            std::memcpy(&bits, x64 ? frame_base - d : frame_base + d, 8);
            break;
        }
        case deopt_loc_kind::frame_addr:
            bits = reinterpret_cast<uintptr_t>(frame_base + mb.byte_off);
            break;
        default: break;
        }
        if (prim::val_rep(mb.rep_tag) == prim::val_rep::f32)
            bits = std::bit_cast<uint32_t>(float(std::bit_cast<double>(bits)));
        live[mb.slot_idx].u64 = bits;
    }
    void* hres = (hdr.frame_flags & DEOPT_FRAME_HAS_HOST_RES) ?
                     const_cast<uint8_t*>(frame_base + hdr.host_res_off) :
                     nullptr;
    void* cout = nullptr;
    if (hdr.frame_flags & DEOPT_FRAME_HAS_OUT_PTR)
        std::memcpy(&cout, frame_base + hdr.out_ptr_home_off, sizeof(cout));
    const deopt_spill_frame frame{
        live, frame_base, hres, cout, site.cp_id, site.fault_kind, site.spill_len, 0u
    };
    auto fn = reinterpret_cast<deopt_frame_spill_cb_t>(uintptr_t(hdr.spill_fn_addr));
    (void)fn(&frame, reinterpret_cast<void*>(uintptr_t(hdr.spill_ctx_addr)));
    if (mapped) (void)::munmap(live, mapped);
}

void fill_trap(uint8_t* dst, size_t n) noexcept {
#if defined(__aarch64__)
    const uint32_t udf = 0x0000DEADu;
    size_t         off = 0;
    for (; off + 4u <= n; off += 4u) std::memcpy(dst + off, &udf, 4u);
    if (off < n) std::memset(dst + off, 0, n - off);
#else
    for (size_t i = 0; i < n; ++i) dst[i] = (i & 1u) ? 0x0Bu : 0x0Fu;
#endif
}

bool write_slab(code_slab& slab, size_t off, const uint8_t* src, size_t bytes) noexcept {
    if (off > CODE_SLAB_BYTES || bytes > CODE_SLAB_BYTES - off) return false;
    if (!bytes) return true;
    uint8_t* rx = slab.rx_base + off;
#if defined(__APPLE__) && defined(__aarch64__)
    {
        std::lock_guard lk(slab.rw_mu);
        ::pthread_jit_write_protect_np(0);
        std::memcpy(rx, src, bytes);
        ::pthread_jit_write_protect_np(1);
        flush_icache(rx, bytes);
    }
    return true;
#elif defined(__linux__)
    if (slab.memfd >= 0) {
        for (size_t done = 0; done < bytes;) {
            const ssize_t n = ::pwrite(slab.memfd, src + done, bytes - done, off_t(off + done));
            if (n > 0)
                done += size_t(n);
            else if (n >= 0 || errno != EINTR)
                return false;
        }
        flush_icache(rx, bytes);
        return true;
    }
#endif
    const size_t    pg  = host_page_size();
    const size_t    st  = off & ~(pg - 1u);
    const size_t    len = align_up((off - st) + bytes, pg);
    std::lock_guard lk(slab.rw_mu);
    if (::mprotect(slab.rx_base + st, len, PROT_READ | PROT_WRITE) != 0) return false;
    std::memcpy(rx, src, bytes);
    flush_icache(rx, bytes);
    return ::mprotect(slab.rx_base + st, len, PROT_READ | PROT_EXEC) == 0;
}

void destroy_slab(code_slab* slab) noexcept {
    if (!slab) return;
#if defined(__APPLE__) || defined(__linux__)
    if (slab->eh_registered && slab->owner_pid == ::getpid())
        __deregister_frame(eh_register_handle(slab->eh_frame));
#endif
    if (slab->rx_base && slab->cap) (void)::munmap(slab->rx_base, slab->cap);
    if (slab->memfd >= 0) (void)::close(slab->memfd);
    slab->~code_slab();
    (void)::munmap(slab, align_up(sizeof(code_slab), host_page_size()));
}

struct pool_state {
    std::mutex              mu{};
    std::atomic<alloc_mode> mode{alloc_mode::normal};
    std::atomic<bool>       prof_quarantine{false};
    std::atomic<bool>       destroyed{false};
    code_slab*              slab_head{nullptr};
    code_subpage*           cur_subpage{nullptr};
    code_subpage*           free_head{nullptr};
    code_subpage*           prof_head{nullptr};
    unit_slot*              unit_free{nullptr};
    size_t                  active_slabs{0};
    size_t                  recycled_subpages{0};
    size_t                  quarantined_subpages{0};
    uint64_t                unit_allocs{0};
    uint64_t                unit_reclaims{0};
    uint16_t                next_slab_idx{1};
    pid_t                   pool_pid{0};

    void push_free(code_subpage& sp) noexcept {
        sp.next_link   = std::exchange(free_head, &sp);
        sp.in_freelist = true;
    }

    void recycle_sp(code_subpage& sp) noexcept {
        sp.used = base_used(sp.idx);
        ++recycled_subpages;
        if (!sp.in_freelist) push_free(sp);
    }

    unit_slot* alloc_slot() noexcept {
        if (!unit_free) {
            const size_t nb  = align_up(UNIT_BATCH * sizeof(unit_slot), host_page_size());
            auto*        arr = static_cast<unit_slot*>(mmap_anon(nb));
            if (!arr) return nullptr;
            for (size_t i = nb / sizeof(unit_slot); i-- > 0;) {
                new (&arr[i]) unit_slot();
                arr[i].next_free = std::exchange(unit_free, &arr[i]);
            }
        }
        unit_slot* s = std::exchange(unit_free, unit_free->next_free);
        s->next_free = nullptr;
        return s;
    }

    code_slab* find_slab(uint16_t idx) const noexcept {
        for (code_slab* s = slab_head; s; s = s->next_slab)
            if (s->slab_idx == idx) return s;
        return nullptr;
    }

    code_slab* extract_idle(code_slab* cand) noexcept {
        if (!cand || cand->total_live_allocs || cand->quarantined_subpages || active_slabs <= 1u)
            return nullptr;
        if (cur_subpage && cur_subpage->owner == cand) cur_subpage = nullptr;
        for (code_subpage** fp = &free_head; *fp;) {
            if ((*fp)->owner == cand) {
                code_subpage* r = std::exchange(*fp, (*fp)->next_link);
                r->next_link    = nullptr;
                r->in_freelist  = false;
            } else {
                fp = &(*fp)->next_link;
            }
        }
        for (code_slab** sp = &slab_head; *sp; sp = &(*sp)->next_slab) {
            if (*sp == cand) {
                *sp = std::exchange(cand->next_slab, nullptr);
                --active_slabs;
                return cand;
            }
        }
        return nullptr;
    }

    ~pool_state() {
        destroyed.store(true, std::memory_order_release);
        std::lock_guard lk(mu);
        cur_subpage = nullptr;
        free_head   = nullptr;
        prof_head   = nullptr;
        while (slab_head) destroy_slab(std::exchange(slab_head, slab_head->next_slab));
        active_slabs = 0;
    }
};

pool_state& get_pool() noexcept {
    static pool_state g_pool;
    return g_pool;
}

void ensure_fork() noexcept {
#if defined(__APPLE__) || defined(__linux__)
    static std::once_flag once;
    auto                  lk = +[] { get_pool().mu.lock(); };
    auto                  ul = +[] { get_pool().mu.unlock(); };
    std::call_once(once, [&] { ::pthread_atfork(lk, ul, ul); });
#endif
}

code_slab* allocate_slab(pid_t pid, uint16_t slab_idx) noexcept {
    const size_t mb   = align_up(sizeof(code_slab), host_page_size());
    void*        meta = mmap_anon(mb);
    if (!meta) return nullptr;
    void* rx    = nullptr;
    int   memfd = -1;
#if defined(__APPLE__) && defined(__aarch64__)
    rx = mmap_anon(CODE_SLAB_BYTES, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_JIT);
#elif defined(__linux__) && defined(SYS_memfd_create)
    memfd = int(::syscall(SYS_memfd_create, "v16_code_slab", MFD_CLOEXEC));
    if (memfd >= 0 && ::ftruncate(memfd, off_t(CODE_SLAB_BYTES)) == 0) {
        void* m = ::mmap(nullptr, CODE_SLAB_BYTES, PROT_READ | PROT_EXEC, MAP_SHARED, memfd, 0);
        if (m != MAP_FAILED) rx = m;
    }
    if (!rx && memfd >= 0) {
        (void)::close(memfd);
        memfd = -1;
    }
#else
    rx = mmap_anon(CODE_SLAB_BYTES, PROT_READ | PROT_EXEC);
#endif
    if (!rx) {
        (void)::munmap(meta, mb);
        return nullptr;
    }
    auto* slab      = new (meta) code_slab();
    slab->rx_base   = static_cast<uint8_t*>(rx);
    slab->cap       = CODE_SLAB_BYTES;
    slab->owner_pid = pid;
    slab->memfd     = memfd;
    slab->slab_idx  = slab_idx;
    for (uint32_t i = 0; i < SUBPAGES_PER_SLAB; ++i)
        slab->subpages[i] = {slab, nullptr, i, base_used(i), 0, false, false, false};
    alignas(64) uint8_t tramp[SLAB_TRAMPOLINE_BYTES];
    if (!build_deopt_slab_trampoline(host_arch(), tramp)
        || !write_slab(*slab, 0u, tramp, sizeof(tramp))) {
        destroy_slab(slab);
        return nullptr;
    }
#if defined(__aarch64__)
    static constexpr uint8_t kCie[16]
        = {1, 'z', 'R', 0, 4, 120, 30, 1, 0, 12, 29, 16, 157, 2, 158, 1};
#else
    static constexpr uint8_t kCie[16]
        = {1, 'z', 'R', 0, 1, 120, 16, 1, 0, 12, 6, 16, 134, 2, 144, 1};
#endif
    std::memcpy(slab->eh_frame.cie_body, kCie, 16);
    slab->eh_frame.pc_begin = reinterpret_cast<uintptr_t>(slab->rx_base);
    slab->eh_frame.pc_range = CODE_SLAB_BYTES;
#if defined(__APPLE__) || defined(__linux__)
    __register_frame(eh_register_handle(slab->eh_frame));
    slab->eh_registered = true;
#endif
    return slab;
}

void release_subpage(pool_state& p, code_slab& slab, uint32_t idx, code_slab*& retired) noexcept {
    if (idx >= SUBPAGES_PER_SLAB || !slab.subpages[idx].live_allocs) return;
    code_subpage& sp = slab.subpages[idx];
    if (slab.total_live_allocs) --slab.total_live_allocs;
    if (--sp.live_allocs > 0u) return;
    if (p.cur_subpage == &sp) p.cur_subpage = nullptr;
    if (p.mode.load(std::memory_order_acquire) == alloc_mode::quarantine_poison) {
#if !defined(__aarch64__) || !defined(__APPLE__)
        if (sp.idx > 0u) {
            uint8_t* base = slab.rx_base + size_t(sp.idx) * CODE_SUBPAGE_BYTES;
            (void)::mprotect(base, CODE_SUBPAGE_BYTES, PROT_NONE);
            sp.poisoned = true;
            return;
        }
#endif
        const size_t        off = size_t(sp.idx) * CODE_SUBPAGE_BYTES + base_used(sp.idx);
        const size_t        len = CODE_SUBPAGE_BYTES - base_used(sp.idx);
        alignas(64) uint8_t trap[4096];
        fill_trap(trap, sizeof(trap));
        for (size_t cur = 0; cur < len; cur += 4096u)
            (void)write_slab(slab, off + cur, trap, std::min<size_t>(len - cur, 4096u));
        sp.poisoned = true;
        return;
    }
    if (p.prof_quarantine.load(std::memory_order_acquire)) {
        if (!sp.in_prof_quarantine) {
            sp.next_link          = std::exchange(p.prof_head, &sp);
            sp.in_prof_quarantine = true;
            ++p.quarantined_subpages;
            ++slab.quarantined_subpages;
        }
        return;
    }
    p.recycle_sp(sp);
    retired = p.extract_idle(&slab);
}

}   // namespace

/// Set subpage recycling vs quarantine-poison allocation mode.
void set_alloc_mode(alloc_mode mode) noexcept {
    ensure_fork();
    auto&           p = get_pool();
    std::lock_guard lk(p.mu);
    p.mode.store(mode, std::memory_order_release);
    if (mode == alloc_mode::quarantine_poison) p.cur_subpage = nullptr;
}

/// Enable or drain profiler subpage quarantine.
void set_profile_quarantine(bool active) noexcept {
    ensure_fork();
    auto&      p       = get_pool();
    code_slab* retired = nullptr;
    {
        std::lock_guard lk(p.mu);
        p.prof_quarantine.store(active, std::memory_order_release);
        while (!active && p.prof_head) {
            code_subpage* sp       = std::exchange(p.prof_head, p.prof_head->next_link);
            sp->next_link          = nullptr;
            sp->in_prof_quarantine = false;
            if (p.quarantined_subpages) --p.quarantined_subpages;
            if (sp->owner->quarantined_subpages) --sp->owner->quarantined_subpages;
            if (!sp->poisoned && !sp->live_allocs) p.recycle_sp(*sp);
            if (code_slab* r = p.extract_idle(sp->owner)) r->next_slab = std::exchange(retired, r);
        }
    }
    while (retired) destroy_slab(std::exchange(retired, retired->next_slab));
}

/// Return true when profiler subpage quarantine is currently enabled.
bool profile_quarantine_active() noexcept {
    return get_pool().prof_quarantine.load(std::memory_order_acquire);
}

/// Return offset-0 deopt trampoline RX address for unit u's owning slab.
uint8_t* slab_trampoline_pc(const compiled_unit* u) noexcept {
    if (!u || !u->slab_idx) return nullptr;
    auto&           p = get_pool();
    std::lock_guard lk(p.mu);
    code_slab*      s = p.find_slab(u->slab_idx);
    return (s && s->owner_pid == ::getpid()) ? s->rx_base : nullptr;
}

/// Emit the per-slab deopt register-save trampoline for arch into out_buf.
size_t build_deopt_slab_trampoline(TargetArch arch, tramp_sp out_buf) noexcept {
    fill_trap(out_buf.data(), out_buf.size());
    const auto helper = uint64_t(reinterpret_cast<uintptr_t>(&v16_run_deopt_spill_trampoline));
    uint8_t*   p      = out_buf.data();
    size_t     pos    = 0;
    auto       put    = [&](const void* s, size_t n) noexcept {
        std::memcpy(p + pos, s, n);
        pos += n;
    };
    if (arch == TargetArch::X86_64) {
        auto il  = [&](std::initializer_list<uint8_t> b) noexcept { put(b.begin(), b.size()); };
        auto xmm = [&](uint8_t opc) noexcept {
            for (uint8_t x = 0; x < 16; ++x) {
                il({0xF2});
                if (x >= 8) il({0x44});
                il({0x0F, opc, uint8_t(0x45u | ((x & 7u) << 3)), uint8_t(int8_t(-128 + x * 8))});
            }
        };
        il({0x55, 0x48, 0x89, 0xE5, 0x48, 0x81, 0xEC, 0x80, 0, 0, 0});
        xmm(0x11u);
        for (int r = 15; r >= 0; --r) {
            if (r >= 8) il({0x41});
            il({uint8_t(0x50 + (r & 7))});
        }
        il({0x4C,
            0x89,
            0xDF,
            0x44,
            0x89,
            0xD6,
            0x48,
            0x89,
            0xE2,
            0x48,
            0x8B,
            0x4D,
            0x00,
            0x48,
            0xB8});
        put(&helper, 8);
        il({0xFF,
            0xD0,
            0x58,
            0x59,
            0x5A,
            0x48,
            0x83,
            0xC4,
            0x18,
            0x5E,
            0x5F,
            0x41,
            0x58,
            0x41,
            0x59});
        xmm(0x10u);
        il({0xC9, 0xC3});
        return pos <= SLAB_TRAMPOLINE_BYTES ? pos : 0u;
    }
    auto put32 = [&](uint32_t w) noexcept { put(&w, 4); };
    for (uint32_t w : {0xA9BF7BFDu, 0x910003FDu, 0xD10803FFu}) put32(w);
    for (uint32_t k = 0; k < 15u; ++k)
        put32(0xA90003E0u | ((2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    for (uint32_t k = 0; k < 16u; ++k)
        put32(0x6D0003E0u | ((32u + 2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    for (uint32_t w : {0xAA1103E0u, 0x2A1003E1u, 0x910003E2u, 0x910043A3u}) put32(w);
    put32(0xD2800010u | (uint32_t(helper & 0xFFFFu) << 5));
    for (uint32_t hw = 1; hw < 4u; ++hw)
        if (const auto c = uint16_t((helper >> (hw * 16u)) & 0xFFFFu))
            put32(0xF2800010u | (hw << 21) | (uint32_t(c) << 5));
    put32(0xD63F0200u);
    for (uint32_t k = 0; k < 8u; ++k)
        put32(0xA94003E0u | ((2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    for (uint32_t k : {0u, 1u, 2u, 3u, 9u, 10u, 11u, 12u})
        put32(0x6D4003E0u | ((32u + 2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    for (uint32_t w : {0x910003BFu, 0xA8C17BFDu, 0xD65F03C0u}) put32(w);
    return pos <= SLAB_TRAMPOLINE_BYTES ? pos : 0u;
}

/// Replace offset-0 trampoline bytes on an idle slab for custom testing.
bool install_slab_trampoline(uint16_t slab_idx, std::span<const uint8_t> code) noexcept {
    if (!slab_idx || code.empty() || code.size() > SLAB_TRAMPOLINE_BYTES) return false;
    ensure_fork();
    auto&           p = get_pool();
    std::lock_guard lk(p.mu);
    code_slab*      slab = p.find_slab(slab_idx);
    if (!slab || slab->owner_pid != ::getpid() || slab->trampoline_live_units > 0u) return false;
    alignas(64) uint8_t buf[SLAB_TRAMPOLINE_BYTES];
    fill_trap(buf, sizeof(buf));
    std::memcpy(buf, code.data(), code.size());
    return write_slab(*slab, 0u, buf, sizeof(buf)) && (slab->custom_trampoline = true);
}

/// Snapshot current code pool slab, subpage, and live unit counters.
code_pool_stats get_code_pool_stats() noexcept {
    ensure_fork();
    auto&           p = get_pool();
    std::lock_guard lk(p.mu);
    if (p.pool_pid && p.pool_pid != ::getpid()) return {};
    const uint64_t live = p.unit_allocs >= p.unit_reclaims ? p.unit_allocs - p.unit_reclaims : 0u;
    return {
        CODE_SUBPAGE_BYTES,
        p.active_slabs,
        p.recycled_subpages,
        p.quarantined_subpages,
        p.unit_allocs,
        p.unit_reclaims,
        live
    };
}

/// Pin and attach up to 8 direct callee compiled_unit dependencies to caller.
bool attach_callee_dependencies(compiled_unit* caller, unit_sp callees) noexcept {
    if (!caller || caller->callee_count || callees.size() > 8u) return false;
    constexpr auto acq = std::memory_order_acquire;
    constexpr auto rlx = std::memory_order_relaxed;
    compiled_unit* held[8]{};
    uint32_t       epochs[8]{};
    uint8_t        n = 0;
    for (compiled_unit* c : callees) {
        if (!c || c == caller || std::find(held, held + n, c) != held + n) continue;
        uint32_t pins = c->detached.load(acq) ? 0u : c->pin_count.load(rlx);
        while (pins && !c->pin_count.compare_exchange_weak(pins, pins + 1u, acq, rlx)) {}
        if (!pins || c->detached.load(acq)) {
            if (pins) release_unit_pin(c);
            for (uint8_t i = 0; i < n; ++i) release_unit_pin(held[i]);
            return false;
        }
        held[n]     = c;
        epochs[n++] = c->unit_epoch.load(acq);
    }
    std::memcpy(caller->callees, held, n * sizeof(compiled_unit*));
    std::memcpy(caller->callee_epochs, epochs, n * sizeof(uint32_t));
    caller->callee_count = n;
    return true;
}

/// Return true if all direct callee units attached to caller remain live at matching epochs.
bool callees_still_attached(const compiled_unit* caller) noexcept {
    if (!caller) return false;
    constexpr auto acq = std::memory_order_acquire;
    for (uint8_t i = 0; i < caller->callee_count; ++i) {
        const auto* c = caller->callees[i];
        if (!c || c->detached.load(acq) || c->unit_epoch.load(acq) != caller->callee_epochs[i])
            return false;
    }
    return true;
}

/// Decrement pin_count and reclaim subpage/callee resources on transition to zero.
void release_unit_pin(compiled_unit* u) noexcept {
    if (!u || u->pin_count.fetch_sub(1u, std::memory_order_acq_rel) != 1u) return;
    auto* slot = reinterpret_cast<unit_slot*>(u);
    if (u->sym_record_id) mark_sym_unloaded(u->sym_record_id);
    if (unit_reclaim_fn fn = std::exchange(u->on_reclaim, nullptr))
        fn(std::exchange(u->reclaim_ctx, nullptr));
    auto& p = get_pool();
    if (p.destroyed.load(std::memory_order_acquire)) return;
    compiled_unit* deps[8]{};
    const uint8_t  dep_n = std::exchange(u->callee_count, 0u);
    for (uint8_t i = 0; i < dep_n; ++i) {
        deps[i]             = std::exchange(u->callees[i], nullptr);
        u->callee_epochs[i] = 0u;
    }
    for (uint8_t i = 0; i < dep_n; ++i) release_unit_pin(deps[i]);

    code_slab* retired = nullptr;
    {
        std::lock_guard lk(p.mu);
        if (p.destroyed.load(std::memory_order_relaxed)) return;
        if (slot->slab && slot->slab->owner_pid == ::getpid()
            && slot->subpage_idx < SUBPAGES_PER_SLAB) {
            if (slot->uses_slab_trampoline && slot->slab->trampoline_live_units)
                --slot->slab->trampoline_live_units;
            release_subpage(p, *slot->slab, slot->subpage_idx, retired);
        }
        slot->clear_alloc();
        u->subpage_base  = nullptr;
        u->entry_count   = 0u;
        u->entry_ptrs[0] = nullptr;
        if (p.pool_pid == ::getpid()) ++p.unit_reclaims;
        slot->next_free = std::exchange(p.unit_free, slot);
    }
    if (retired) destroy_slab(retired);
}

/// Materialize one CompiledArtifact into a W^X slab subpage with 64B-aligned entry point.
compiled_unit* acquire_compiled_unit(entry_sp entries) noexcept {
    if (entries.size() != 1u) return nullptr;
    const code_entry_spec&  spec = entries[0];
    const CompiledArtifact* art  = spec.artifact;
    if (!art || !art->ok() || art->arch != host_arch() || art->raw_buffer.empty()
        || art->entry_offset > art->raw_buffer.size())
        return nullptr;
    const size_t pad         = (64u - (art->entry_offset & 63u)) & 63u;
    const size_t entry_off   = pad + art->entry_offset;
    const size_t alloc_bytes = align_up(pad + art->raw_buffer.size(), 64u);
    if (alloc_bytes > CODE_SUBPAGE_BYTES - SLAB_TRAMPOLINE_BYTES) return nullptr;
    for (uint32_t rel : art->tramp_relocs)
        if (size_t(art->entry_offset) + rel + 4u > art->raw_buffer.size()
            || (art->arch == TargetArch::ARM64 && ((entry_off + rel) & 3u) != 0u))
            return nullptr;

    ensure_fork();
    const pid_t   pid           = ::getpid();
    auto&         p             = get_pool();
    unit_slot*    slot          = nullptr;
    code_slab*    slab          = nullptr;
    code_subpage* sp            = nullptr;
    bool          warm          = false;
    bool          restore_tramp = false;
    size_t        off           = 0u;
    {
        std::lock_guard lk(p.mu);
        if (p.pool_pid && p.pool_pid != pid) {
            p.cur_subpage          = nullptr;
            p.free_head            = nullptr;
            p.prof_head            = nullptr;
            p.slab_head            = nullptr;
            p.active_slabs         = 0u;
            p.quarantined_subpages = 0u;
            p.pool_pid             = pid;
        }
        if (!p.pool_pid) {
            p.pool_pid = pid;
            warm       = true;
        }
        if (!(slot = p.alloc_slot())) return nullptr;
        const bool excl   = p.mode.load(std::memory_order_acquire) == alloc_mode::quarantine_poison;
        auto       compat = [&](code_subpage* c) noexcept {
            return c && size_t(c->used) + alloc_bytes <= CODE_SUBPAGE_BYTES
                   && (art->tramp_relocs.empty() || !c->owner->custom_trampoline
                       || !c->owner->total_live_allocs);
        };
        sp = (!excl && compat(p.cur_subpage)) ? p.cur_subpage : nullptr;
        for (code_subpage** fp = &p.free_head; !sp && *fp; fp = &(*fp)->next_link) {
            if (compat(*fp)) {
                sp              = std::exchange(*fp, (*fp)->next_link);
                sp->next_link   = nullptr;
                sp->in_freelist = false;
            }
        }
        if (!sp) {
            uint16_t idx = p.next_slab_idx++;
            if (!idx) idx = p.next_slab_idx++;
            if (!(slab = allocate_slab(pid, idx))) {
                slot->next_free = std::exchange(p.unit_free, slot);
                return nullptr;
            }
            slab->next_slab = std::exchange(p.slab_head, slab);
            ++p.active_slabs;
            p.push_free(slab->subpages[0]);
            for (uint32_t i = SUBPAGES_PER_SLAB - 1u; i >= 2u; --i) p.push_free(slab->subpages[i]);
            sp = &slab->subpages[1];
        }
        if (!excl) p.cur_subpage = sp;
        slab = sp->owner;
        if (!art->tramp_relocs.empty()) {
            slot->uses_slab_trampoline = true;
            ++slab->trampoline_live_units;
            restore_tramp = std::exchange(slab->custom_trampoline, false);
        }
        off = size_t(sp->idx) * CODE_SUBPAGE_BYTES + sp->used;
        sp->used += uint32_t(alloc_bytes);
        ++sp->live_allocs;
        ++slab->total_live_allocs;
    }
    if (warm) warm_sym_arena();

    alignas(64) uint8_t stage[CODE_SUBPAGE_BYTES]{};
    std::memcpy(stage + pad, art->raw_buffer.data(), art->raw_buffer.size());
    bool ok = true;
    if (restore_tramp) {
        alignas(64) uint8_t tramp[SLAB_TRAMPOLINE_BYTES];
        ok = build_deopt_slab_trampoline(host_arch(), tramp)
             && write_slab(*slab, 0u, tramp, sizeof(tramp));
    }
    for (uint32_t rel : art->tramp_relocs) {
        if (!ok) break;
        const size_t  poff = entry_off + rel;
        const int64_t ps   = int64_t(off + poff);
        if (art->arch == TargetArch::ARM64) {
            const int64_t dw = (-ps) / 4;
            if ((ps & 3) || dw < -(1LL << 25) || dw >= (1LL << 25)) {
                ok = false;
                break;
            }
            uint32_t w = 0;
            std::memcpy(&w, stage + poff, 4);
            w = (w & 0xFC000000u) | (uint32_t(int32_t(dw)) & 0x03FFFFFFu);
            std::memcpy(stage + poff, &w, 4);
        } else {
            const int64_t d = -(ps + 4);
            if (d < INT32_MIN || d > INT32_MAX) {
                ok = false;
                break;
            }
            const auto disp = int32_t(d);
            std::memcpy(stage + poff, &disp, 4);
        }
    }
    if (ok) ok = write_slab(*slab, off, stage, alloc_bytes);
    if (!ok) {
        code_slab* retired = nullptr;
        {
            std::lock_guard lk(p.mu);
            if (slot->uses_slab_trampoline && slab->trampoline_live_units)
                --slab->trampoline_live_units;
            slot->clear_alloc();
            release_subpage(p, *slab, sp->idx, retired);
            slot->next_free = std::exchange(p.unit_free, slot);
        }
        if (retired) destroy_slab(retired);
        return nullptr;
    }

    compiled_unit& u  = slot->unit;
    uint32_t       ep = u.unit_epoch.load(std::memory_order_relaxed) + 1u;
    if (!ep) ep = 1u;
    slot->slab           = slab;
    slot->subpage_idx    = sp->idx;
    slot->alloc_offset   = uint32_t(off);
    slot->alloc_bytes    = uint32_t(alloc_bytes);
    u.expected_dep_epoch = 0u;
    u.detached.store(0u, std::memory_order_relaxed);
    u.subpage_count          = 1u;
    u.slab_idx               = slab->slab_idx;
    u.subpage_base           = slab->rx_base + size_t(sp->idx) * CODE_SUBPAGE_BYTES;
    u.metrics                = prim::compile_metrics{};
    u.metrics.hot_code_bytes = uint16_t(std::min<size_t>(art->code_size(), UINT16_MAX));
    u.code_bytes             = uint32_t(art->code_size());
    u.entry_count            = 1u;
    u.entry_ptrs[0]          = slab->rx_base + off + entry_off;
    u.reclaim_ctx            = nullptr;
    u.on_reclaim             = nullptr;
    const auto pc0           = reinterpret_cast<uintptr_t>(u.entry_ptrs[0]);
    u.sym_record_id          = register_sym_record(pc0, pc0 + art->code_size(), spec);
    {
        std::lock_guard lk(p.mu);
        ++p.unit_allocs;
    }
    u.unit_epoch.store(ep, std::memory_order_release);
    u.pin_count.store(1u, std::memory_order_release);
    return &u;
}

}   // namespace v16::substrate
