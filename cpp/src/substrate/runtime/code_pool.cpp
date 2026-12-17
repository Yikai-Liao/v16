// SPDX-License-Identifier: MIT
#include "substrate/runtime/code_pool.hpp"
#include "substrate/prim/ir.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <new>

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
inline constexpr size_t   MAX_IDLE_SLABS    = 1u;
inline constexpr size_t   UNIT_HEADER_BATCH = 256u;
inline constexpr uint32_t INVALID_SUBPAGE   = 0xFFFFFFFFu;

constexpr size_t align_up(size_t v, size_t a) noexcept { return (v + a - 1u) & ~(a - 1u); }

size_t host_page_size() noexcept {
#if defined(__APPLE__) || defined(__linux__)
    static const size_t ps = [] {
        const long r = ::sysconf(_SC_PAGESIZE);
        return r > 0 ? static_cast<size_t>(r) : size_t{4096};
    }();
    return ps;
#else
    return 4096u;
#endif
}

void flush_icache(void* addr, size_t bytes) noexcept {
    if (bytes == 0u) return;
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

void init_eh_frame(eh_frame_record& rec, const uint8_t* rx_base, size_t bytes) noexcept {
    rec = eh_frame_record{};
#if defined(__aarch64__)
    static constexpr uint8_t kCie[16]
        = {1, 'z', 'R', 0, 4, 0x78, 30, 1, 0, 0x0c, 29, 16, 0x9d, 2, 0x9e, 1};
#else
    static constexpr uint8_t kCie[16]
        = {1, 'z', 'R', 0, 1, 0x78, 16, 1, 0, 0x0c, 6, 16, 0x86, 2, 0x90, 1};
#endif
    std::memcpy(rec.cie_body, kCie, sizeof(kCie));
    rec.pc_begin = reinterpret_cast<uintptr_t>(rx_base);
    rec.pc_range = bytes;
}

constexpr uint32_t subpage_base_used(uint32_t idx) noexcept {
    return idx == 0u ? SLAB_TRAMPOLINE_BYTES : 0u;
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
};
static_assert(std::is_standard_layout_v<compiled_unit> && std::is_standard_layout_v<unit_slot>);

extern "C" void v16_run_deopt_spill_trampoline(
    const uint8_t* meta_ptr, uint32_t plan_idx, const uint64_t* reg_dump, const uint8_t* frame_base
) noexcept {
    if (!meta_ptr || !reg_dump || !frame_base) return;
    deopt_meta_header hdr{};
    std::memcpy(&hdr, meta_ptr, sizeof(hdr));
    if (hdr.spill_fn_addr == 0ULL || plan_idx >= hdr.site_count) return;

    const uint8_t*  site_base = meta_ptr + sizeof(deopt_meta_header);
    deopt_meta_site site{};
    std::memcpy(&site, site_base + size_t(plan_idx) * sizeof(site), sizeof(site));
    const uint8_t* bind_base = site_base + size_t(hdr.site_count) * sizeof(deopt_meta_site);

    v16_val_slot  inline_slots[256]{};
    size_t        mapped_bytes = 0u;
    v16_val_slot* live         = nullptr;
    if (site.spill_len > 0u) {
        if (site.spill_len <= 256u) {
            live = inline_slots;
        } else {
            mapped_bytes
                = align_up(size_t(site.spill_len) * sizeof(v16_val_slot), host_page_size());
            void* mem = ::mmap(
                nullptr, mapped_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0
            );
            if (mem == MAP_FAILED) return;
            live = static_cast<v16_val_slot*>(mem);
        }
    }
    const bool   is_x64   = hdr.is_x86_64 != 0u;
    const size_t fpr_base = is_x64 ? 16u : 32u;
    for (uint16_t i = 0u; i < site.binding_count; ++i) {
        deopt_meta_binding mb{};
        std::memcpy(&mb, bind_base + (size_t(site.binding_offset) + i) * sizeof(mb), sizeof(mb));
        if (!live || mb.slot_idx >= site.spill_len) continue;
        uint64_t   bits = 0ULL;
        const auto kind = static_cast<deopt_loc_kind>(mb.loc_kind);
        if (kind == deopt_loc_kind::gpr) {
            bits = reg_dump[uint32_t(mb.byte_off) & 31u];
        } else if (kind == deopt_loc_kind::fpr) {
            bits = reg_dump[fpr_base + (uint32_t(mb.byte_off) & 31u)];
        } else if (kind == deopt_loc_kind::spill_slot) {
            const int32_t disp = hdr.spill_bias + mb.byte_off;
            std::memcpy(&bits, is_x64 ? frame_base - disp : frame_base + disp, sizeof(bits));
        } else if (kind == deopt_loc_kind::const_bits) {
            bits = mb.imm_bits;
        } else {
            bits = reinterpret_cast<uintptr_t>(frame_base + mb.byte_off);
        }
        if (static_cast<prim::val_rep>(mb.rep_tag) == prim::val_rep::f32) {
            const auto fv         = static_cast<float>(std::bit_cast<double>(bits));
            live[mb.slot_idx].u64 = std::bit_cast<uint32_t>(fv);
        } else {
            live[mb.slot_idx].u64 = bits;
        }
    }
    void* host_res = (hdr.frame_flags & DEOPT_FRAME_HAS_HOST_RES) ?
                         const_cast<uint8_t*>(frame_base + hdr.host_res_off) :
                         nullptr;
    void* call_out = nullptr;
    if (hdr.frame_flags & DEOPT_FRAME_HAS_OUT_PTR) {
        std::memcpy(&call_out, frame_base + hdr.out_ptr_home_off, sizeof(call_out));
    }
    const deopt_spill_frame frame{
        live, frame_base, host_res, call_out, site.cp_id, site.fault_kind, site.spill_len, 0u
    };
    auto fn = reinterpret_cast<deopt_frame_spill_cb_t>(static_cast<uintptr_t>(hdr.spill_fn_addr));
    (void)fn(&frame, reinterpret_cast<void*>(static_cast<uintptr_t>(hdr.spill_ctx_addr)));
    if (mapped_bytes > 0u) (void)::munmap(live, mapped_bytes);
}

void fill_trap_bytes(uint8_t* dst, size_t bytes) noexcept {
#if defined(__aarch64__)
    const uint32_t udf = 0x0000DEADu;
    size_t         off = 0;
    for (; off + 4u <= bytes; off += 4u) std::memcpy(dst + off, &udf, 4u);
    if (off < bytes) std::memset(dst + off, 0, bytes - off);
#else
    for (size_t i = 0; i < bytes; ++i) dst[i] = (i & 1u) ? 0x0Bu : 0x0Fu;
#endif
}

bool write_slab_bytes(code_slab& slab, size_t off, const uint8_t* src, size_t bytes) noexcept {
    if (off > CODE_SLAB_BYTES || bytes > CODE_SLAB_BYTES - off) return false;
    if (bytes == 0u) return true;
    uint8_t* rx_dst = slab.rx_base + off;
#if defined(__APPLE__) && defined(__aarch64__)
    std::lock_guard<std::mutex> lk(slab.rw_mu);
    ::pthread_jit_write_protect_np(0);
    std::memcpy(rx_dst, src, bytes);
    ::pthread_jit_write_protect_np(1);
    flush_icache(rx_dst, bytes);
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
        flush_icache(rx_dst, bytes);
        return true;
    }
#endif
    const size_t                pg  = host_page_size();
    const size_t                st  = off & ~(pg - 1u);
    const size_t                len = align_up((off - st) + bytes, pg);
    std::lock_guard<std::mutex> lk(slab.rw_mu);
    if (::mprotect(slab.rx_base + st, len, PROT_READ | PROT_WRITE) != 0) return false;
    std::memcpy(rx_dst, src, bytes);
    flush_icache(rx_dst, bytes);
    return ::mprotect(slab.rx_base + st, len, PROT_READ | PROT_EXEC) == 0;
}

void poison_subpage(code_slab& slab, code_subpage& sp) noexcept {
    const size_t off = size_t(sp.idx) * CODE_SUBPAGE_BYTES + subpage_base_used(sp.idx);
    const size_t len = CODE_SUBPAGE_BYTES - subpage_base_used(sp.idx);
#if !defined(__aarch64__) || !defined(__APPLE__)
    if (sp.idx > 0u) {
        (void)::mprotect(
            slab.rx_base + size_t(sp.idx) * CODE_SUBPAGE_BYTES, CODE_SUBPAGE_BYTES, PROT_NONE
        );
        sp.poisoned = true;
        return;
    }
#endif
    alignas(64) uint8_t trap[4096];
    fill_trap_bytes(trap, sizeof(trap));
    for (size_t cur = 0; cur < len;) {
        const size_t chunk = std::min<size_t>(len - cur, sizeof(trap));
        (void)write_slab_bytes(slab, off + cur, trap, chunk);
        cur += chunk;
    }
    sp.poisoned = true;
}

void destroy_slab(code_slab* slab) noexcept {
    if (!slab) return;
#if defined(__APPLE__) || defined(__linux__)
    if (slab->eh_registered && slab->owner_pid == ::getpid()) {
        __deregister_frame(&slab->eh_frame);
        slab->eh_registered = false;
    }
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
    code_subpage*           prof_quarantine_head{nullptr};
    unit_slot*              unit_free_head{nullptr};
    size_t                  active_slabs{0};
    size_t                  recycled_subpages{0};
    size_t                  quarantined_subpages{0};
    uint64_t                unit_allocs{0};
    uint64_t                unit_reclaims{0};
    uint16_t                next_slab_idx{1};
    pid_t                   pool_pid{0};

    void push_free(code_subpage& sp) noexcept {
        sp.next_link   = free_head;
        sp.in_freelist = true;
        free_head      = &sp;
    }

    unit_slot* alloc_unit_slot_locked() noexcept {
        if (!unit_free_head) {
            const size_t bytes = align_up(UNIT_HEADER_BATCH * sizeof(unit_slot), host_page_size());
            void*        mem   = ::mmap(
                nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0
            );
            if (mem == MAP_FAILED) return nullptr;
            auto* arr = static_cast<unit_slot*>(mem);
            for (size_t i = bytes / sizeof(unit_slot); i-- > 0;) {
                new (&arr[i]) unit_slot();
                arr[i].next_free = unit_free_head;
                unit_free_head   = &arr[i];
            }
        }
        unit_slot* s   = unit_free_head;
        unit_free_head = s->next_free;
        s->next_free   = nullptr;
        return s;
    }

    code_slab* find_slab(uint16_t idx) const noexcept {
        for (code_slab* s = slab_head; s; s = s->next_slab) {
            if (s->slab_idx == idx) return s;
        }
        return nullptr;
    }

    code_slab* maybe_extract_idle(code_slab* cand) noexcept {
        if (!cand || cand->total_live_allocs || cand->quarantined_subpages
            || active_slabs <= MAX_IDLE_SLABS) {
            return nullptr;
        }
        if (cur_subpage && cur_subpage->owner == cand) cur_subpage = nullptr;
        for (code_subpage** fp = &free_head; *fp;) {
            if ((*fp)->owner == cand) {
                code_subpage* r = *fp;
                *fp             = r->next_link;
                r->next_link    = nullptr;
                r->in_freelist  = false;
            } else {
                fp = &(*fp)->next_link;
            }
        }
        for (code_slab** sp = &slab_head; *sp; sp = &(*sp)->next_slab) {
            if (*sp == cand) {
                *sp             = cand->next_slab;
                cand->next_slab = nullptr;
                --active_slabs;
                return cand;
            }
        }
        return nullptr;
    }

    void reset_fork(pid_t pid) noexcept {
        cur_subpage = free_head = prof_quarantine_head = nullptr;
        slab_head                                      = nullptr;
        active_slabs = quarantined_subpages = 0;
        pool_pid                            = pid;
    }

    ~pool_state() {
        destroyed.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mu);
        cur_subpage = free_head = prof_quarantine_head = nullptr;
        while (slab_head) {
            code_slab* s = slab_head;
            slab_head    = s->next_slab;
            destroy_slab(s);
        }
        active_slabs = 0;
    }
};

pool_state& get_pool() noexcept {
    static pool_state g_pool;
    return g_pool;
}

void ensure_fork_guards() noexcept {
#if defined(__APPLE__) || defined(__linux__)
    static std::once_flag once;
    std::call_once(once, [] {
        ::pthread_atfork(
            +[] { get_pool().mu.lock(); },
            +[] { get_pool().mu.unlock(); },
            +[] { get_pool().mu.unlock(); }
        );
    });
#endif
}

code_slab* allocate_slab(pid_t pid, uint16_t slab_idx) noexcept {
    const size_t meta_bytes = align_up(sizeof(code_slab), host_page_size());
    void*        meta
        = ::mmap(nullptr, meta_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (meta == MAP_FAILED) return nullptr;
    void* rx    = MAP_FAILED;
    int   memfd = -1;
#if defined(__APPLE__) && defined(__aarch64__)
    rx = ::mmap(
        nullptr,
        CODE_SLAB_BYTES,
        PROT_READ | PROT_WRITE | PROT_EXEC,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT,
        -1,
        0
    );
#elif defined(__linux__) && defined(SYS_memfd_create)
    memfd = static_cast<int>(::syscall(SYS_memfd_create, "v16_code_slab", MFD_CLOEXEC));
    if (memfd >= 0 && ::ftruncate(memfd, off_t(CODE_SLAB_BYTES)) == 0) {
        rx = ::mmap(nullptr, CODE_SLAB_BYTES, PROT_READ | PROT_EXEC, MAP_SHARED, memfd, 0);
    }
    if (rx == MAP_FAILED && memfd >= 0) {
        (void)::close(memfd);
        memfd = -1;
    }
#else
    rx = ::mmap(
        nullptr, CODE_SLAB_BYTES, PROT_READ | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0
    );
#endif
    if (rx == MAP_FAILED) {
        (void)::munmap(meta, meta_bytes);
        return nullptr;
    }
    auto* slab      = new (meta) code_slab();
    slab->rx_base   = static_cast<uint8_t*>(rx);
    slab->cap       = CODE_SLAB_BYTES;
    slab->owner_pid = pid;
    slab->memfd     = memfd;
    slab->slab_idx  = slab_idx;
    for (uint32_t i = 0; i < SUBPAGES_PER_SLAB; ++i) {
        slab->subpages[i].owner = slab;
        slab->subpages[i].idx   = i;
        slab->subpages[i].used  = subpage_base_used(i);
    }
    alignas(64) uint8_t tramp[SLAB_TRAMPOLINE_BYTES];
    if (build_deopt_slab_trampoline(host_arch(), tramp) == 0u
        || !write_slab_bytes(*slab, 0u, tramp, sizeof(tramp))) {
        destroy_slab(slab);
        return nullptr;
    }
    init_eh_frame(slab->eh_frame, slab->rx_base, CODE_SLAB_BYTES);
#if defined(__APPLE__) || defined(__linux__)
    __register_frame(&slab->eh_frame);
    slab->eh_registered = true;
#endif
    return slab;
}

void release_subpage_locked(
    pool_state& p, code_slab& slab, uint32_t idx, code_slab*& retired
) noexcept {
    if (idx >= SUBPAGES_PER_SLAB || slab.subpages[idx].live_allocs == 0u) return;
    code_subpage& sp = slab.subpages[idx];
    --sp.live_allocs;
    if (slab.total_live_allocs > 0u) --slab.total_live_allocs;
    if (sp.live_allocs > 0u) return;
    if (p.cur_subpage == &sp) p.cur_subpage = nullptr;
    if (p.mode.load(std::memory_order_acquire) == alloc_mode::quarantine_poison) {
        poison_subpage(slab, sp);
        return;
    }
    if (p.prof_quarantine.load(std::memory_order_acquire)) {
        if (!sp.in_prof_quarantine) {
            sp.next_link           = p.prof_quarantine_head;
            sp.in_prof_quarantine  = true;
            p.prof_quarantine_head = &sp;
            ++p.quarantined_subpages;
            ++slab.quarantined_subpages;
        }
        return;
    }
    sp.used = subpage_base_used(sp.idx);
    ++p.recycled_subpages;
    if (!sp.in_freelist) p.push_free(sp);
    retired = p.maybe_extract_idle(&slab);
}

}   // namespace

void set_alloc_mode(alloc_mode mode) noexcept {
    ensure_fork_guards();
    auto&                       p = get_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    p.mode.store(mode, std::memory_order_release);
    if (mode == alloc_mode::quarantine_poison) p.cur_subpage = nullptr;
}

alloc_mode get_alloc_mode() noexcept { return get_pool().mode.load(std::memory_order_acquire); }

void set_profile_quarantine(bool active) noexcept {
    ensure_fork_guards();
    auto&      p       = get_pool();
    code_slab* retired = nullptr;
    {
        std::lock_guard<std::mutex> lk(p.mu);
        p.prof_quarantine.store(active, std::memory_order_release);
        if (!active) {
            while (p.prof_quarantine_head) {
                code_subpage* sp       = p.prof_quarantine_head;
                p.prof_quarantine_head = sp->next_link;
                sp->next_link          = nullptr;
                sp->in_prof_quarantine = false;
                if (p.quarantined_subpages) --p.quarantined_subpages;
                if (sp->owner->quarantined_subpages) --sp->owner->quarantined_subpages;
                if (!sp->poisoned && sp->live_allocs == 0u) {
                    sp->used = subpage_base_used(sp->idx);
                    ++p.recycled_subpages;
                    if (!sp->in_freelist) p.push_free(*sp);
                }
                if (code_slab* r = p.maybe_extract_idle(sp->owner)) {
                    r->next_slab = retired;
                    retired      = r;
                }
            }
        }
    }
    while (retired) {
        code_slab* n = retired->next_slab;
        destroy_slab(retired);
        retired = n;
    }
}

bool profile_quarantine_active() noexcept {
    return get_pool().prof_quarantine.load(std::memory_order_acquire);
}

uint8_t* slab_trampoline_pc(const compiled_unit* u) noexcept {
    if (!u || u->slab_idx == 0u) return nullptr;
    auto&                       p = get_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    code_slab*                  s = p.find_slab(u->slab_idx);
    return (s && s->owner_pid == ::getpid()) ? s->rx_base : nullptr;
}

size_t build_deopt_slab_trampoline(
    TargetArch arch, std::span<uint8_t, SLAB_TRAMPOLINE_BYTES> out_buf
) noexcept {
    fill_trap_bytes(out_buf.data(), out_buf.size());
    const auto helper
        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&v16_run_deopt_spill_trampoline));
    uint8_t* p   = out_buf.data();
    size_t   pos = 0;
    if (arch == TargetArch::X86_64) {
        auto put = [&](std::initializer_list<uint8_t> bs) noexcept {
            for (uint8_t b : bs) p[pos++] = b;
        };
        put({0x55, 0x48, 0x89, 0xE5, 0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00});
        for (uint8_t x = 0; x < 16; ++x) {
            const auto d8 = uint8_t(int8_t(-128 + x * 8));
            if (x < 8)
                put({0xF2, 0x0F, 0x11, uint8_t(0x45u | (x << 3)), d8});
            else
                put({0xF2, 0x44, 0x0F, 0x11, uint8_t(0x45u | ((x & 7u) << 3)), d8});
        }
        for (int r = 15; r >= 8; --r) put({0x41, uint8_t(0x50 + (r & 7))});
        for (int r = 7; r >= 0; --r) put({uint8_t(0x50 + r)});
        put(
            {0x4C,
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
             0xB8}
        );
        std::memcpy(p + pos, &helper, 8);
        pos += 8;
        put(
            {0xFF,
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
             0x59}
        );
        for (uint8_t x = 0; x < 16; ++x) {
            const auto d8 = uint8_t(int8_t(-128 + x * 8));
            if (x < 8)
                put({0xF2, 0x0F, 0x10, uint8_t(0x45u | (x << 3)), d8});
            else
                put({0xF2, 0x44, 0x0F, 0x10, uint8_t(0x45u | ((x & 7u) << 3)), d8});
        }
        put({0xC9, 0xC3});
        return pos <= SLAB_TRAMPOLINE_BYTES ? pos : 0u;
    }
    auto put32 = [&](uint32_t w) noexcept {
        std::memcpy(p + pos, &w, 4);
        pos += 4;
    };
    put32(0xA9BF7BFDu);
    put32(0x910003FDu);
    put32(0xD10803FFu);
    for (uint32_t k = 0; k < 15u; ++k)
        put32(0xA90003E0u | ((2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    for (uint32_t k = 0; k < 16u; ++k)
        put32(0x6D0003E0u | ((32u + 2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    put32(0xAA1103E0u);
    put32(0x2A1003E1u);
    put32(0x910003E2u);
    put32(0x910043A3u);
    put32(0xD2800010u | (uint32_t(helper & 0xFFFFu) << 5));
    for (uint32_t hw = 1; hw < 4u; ++hw) {
        if (const auto c = uint16_t((helper >> (hw * 16u)) & 0xFFFFu)) {
            put32(0xF2800010u | (hw << 21) | (uint32_t(c) << 5));
        }
    }
    put32(0xD63F0200u);
    for (uint32_t k = 0; k < 8u; ++k)
        put32(0xA94003E0u | ((2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    for (uint32_t k : {0u, 1u, 2u, 3u, 9u, 10u, 11u, 12u}) {
        put32(0x6D4003E0u | ((32u + 2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    }
    put32(0x910003BFu);
    put32(0xA8C17BFDu);
    put32(0xD65F03C0u);
    return pos <= SLAB_TRAMPOLINE_BYTES ? pos : 0u;
}

bool install_slab_trampoline(uint16_t slab_idx, std::span<const uint8_t> code) noexcept {
    if (slab_idx == 0u || code.empty() || code.size() > SLAB_TRAMPOLINE_BYTES) return false;
    ensure_fork_guards();
    auto&                       p = get_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    code_slab*                  slab = p.find_slab(slab_idx);
    if (!slab || slab->owner_pid != ::getpid() || slab->trampoline_live_units > 0u) return false;
    alignas(64) uint8_t buf[SLAB_TRAMPOLINE_BYTES];
    fill_trap_bytes(buf, sizeof(buf));
    std::memcpy(buf, code.data(), code.size());
    if (!write_slab_bytes(*slab, 0u, buf, sizeof(buf))) return false;
    slab->custom_trampoline = true;
    return true;
}

code_pool_stats get_code_pool_stats() noexcept {
    ensure_fork_guards();
    auto&                       p = get_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    if (p.pool_pid != 0 && p.pool_pid != ::getpid()) return {};
    return {
        CODE_SUBPAGE_BYTES,
        p.active_slabs,
        p.recycled_subpages,
        p.quarantined_subpages,
        p.unit_allocs,
        p.unit_reclaims,
        p.unit_allocs >= p.unit_reclaims ? p.unit_allocs - p.unit_reclaims : 0u
    };
}

bool attach_callee_dependencies(
    compiled_unit* caller, std::span<compiled_unit* const> callees
) noexcept {
    if (!caller || caller->callee_count != 0u || callees.size() > 8u) return false;
    compiled_unit* held[8]{};
    uint32_t       epochs[8]{};
    uint8_t        count = 0;
    for (compiled_unit* c : callees) {
        if (!c || c == caller) continue;
        bool dup = false;
        for (uint8_t i = 0; i < count; ++i) dup = dup || (held[i] == c);
        if (dup) continue;
        uint32_t pins = c->detached.load(std::memory_order_acquire) ?
                            0u :
                            c->pin_count.load(std::memory_order_relaxed);
        while (pins != 0u
               && !c->pin_count.compare_exchange_weak(
                   pins, pins + 1u, std::memory_order_acquire, std::memory_order_relaxed
               )) {}
        if (pins == 0u || c->detached.load(std::memory_order_acquire) != 0u) {
            if (pins != 0u) release_unit_pin(c);
            for (uint8_t i = 0; i < count; ++i) release_unit_pin(held[i]);
            return false;
        }
        held[count]     = c;
        epochs[count++] = c->unit_epoch.load(std::memory_order_acquire);
    }
    for (uint8_t i = 0; i < count; ++i) {
        caller->callees[i]       = held[i];
        caller->callee_epochs[i] = epochs[i];
    }
    caller->callee_count = count;
    return true;
}

bool callees_still_attached(const compiled_unit* caller) noexcept {
    if (!caller) return false;
    for (uint8_t i = 0; i < caller->callee_count; ++i) {
        const auto* c = caller->callees[i];
        if (!c || c->detached.load(std::memory_order_acquire)
            || c->unit_epoch.load(std::memory_order_acquire) != caller->callee_epochs[i]) {
            return false;
        }
    }
    return true;
}

void release_unit_pin(compiled_unit* u) noexcept {
    if (!u || u->pin_count.fetch_sub(1u, std::memory_order_acq_rel) != 1u) return;
    auto* slot = reinterpret_cast<unit_slot*>(u);
    if (u->sym_record_id != 0u) mark_sym_unloaded(u->sym_record_id);
    if (unit_reclaim_fn fn = std::exchange(u->on_reclaim, nullptr)) {
        fn(std::exchange(u->reclaim_ctx, nullptr));
    }
    auto& p = get_pool();
    if (p.destroyed.load(std::memory_order_acquire)) return;
    compiled_unit* deps[8]{};
    const uint8_t  dep_n = std::exchange(u->callee_count, 0u);
    for (uint8_t i = 0; i < dep_n; ++i) {
        deps[i]             = std::exchange(u->callees[i], nullptr);
        u->callee_epochs[i] = 0;
    }
    for (uint8_t i = 0; i < dep_n; ++i) release_unit_pin(deps[i]);

    code_slab* retired = nullptr;
    {
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.destroyed.load(std::memory_order_relaxed)) return;
        if (slot->slab && slot->slab->owner_pid == ::getpid()
            && slot->subpage_idx < SUBPAGES_PER_SLAB) {
            if (slot->uses_slab_trampoline && slot->slab->trampoline_live_units > 0u) {
                --slot->slab->trampoline_live_units;
            }
            release_subpage_locked(p, *slot->slab, slot->subpage_idx, retired);
        }
        slot->uses_slab_trampoline = false;
        slot->slab                 = nullptr;
        slot->subpage_idx          = INVALID_SUBPAGE;
        slot->alloc_offset = slot->alloc_bytes = 0;
        u->subpage_base                        = nullptr;
        u->entry_count                         = 0;
        u->entry_ptrs[0]                       = nullptr;
        if (p.pool_pid == ::getpid()) ++p.unit_reclaims;
        slot->next_free  = p.unit_free_head;
        p.unit_free_head = slot;
    }
    if (retired) destroy_slab(retired);
}

compiled_unit* acquire_compiled_unit(std::span<const code_entry_spec> entries) noexcept {
    if (entries.size() != 1u) return nullptr;
    const code_entry_spec&  spec = entries[0];
    const CompiledArtifact* art  = spec.artifact;
    if (!art || !art->ok() || art->arch != host_arch() || art->raw_buffer.empty()
        || art->entry_offset > art->raw_buffer.size()) {
        return nullptr;
    }
    const size_t pad         = (64u - (art->entry_offset & 63u)) & 63u;
    const size_t entry_off   = pad + art->entry_offset;
    const size_t alloc_bytes = align_up(pad + art->raw_buffer.size(), 64u);
    if (alloc_bytes > CODE_SUBPAGE_BYTES - SLAB_TRAMPOLINE_BYTES) return nullptr;
    for (uint32_t rel : art->tramp_relocs) {
        if (size_t(art->entry_offset) + rel + 4u > art->raw_buffer.size()
            || (art->arch == TargetArch::ARM64 && ((entry_off + rel) & 3u) != 0u)) {
            return nullptr;
        }
    }

    ensure_fork_guards();
    const pid_t   pid           = ::getpid();
    auto&         p             = get_pool();
    unit_slot*    slot          = nullptr;
    code_slab*    slab          = nullptr;
    code_subpage* sp            = nullptr;
    bool          warm          = false;
    bool          restore_tramp = false;
    size_t        off           = 0u;
    {
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.pool_pid != 0 && p.pool_pid != pid) p.reset_fork(pid);
        if (p.pool_pid == 0) {
            p.pool_pid = pid;
            warm       = true;
        }
        slot = p.alloc_unit_slot_locked();
        if (!slot) return nullptr;
        const bool excl   = p.mode.load(std::memory_order_acquire) == alloc_mode::quarantine_poison;
        auto       compat = [&](code_subpage* c) noexcept {
            return c && size_t(c->used) + alloc_bytes <= CODE_SUBPAGE_BYTES
                   && (art->tramp_relocs.empty() || !c->owner->custom_trampoline
                       || c->owner->total_live_allocs == 0u);
        };
        sp = (!excl && compat(p.cur_subpage)) ? p.cur_subpage : nullptr;
        if (!sp) {
            for (code_subpage** fp = &p.free_head; *fp; fp = &(*fp)->next_link) {
                if (compat(*fp)) {
                    sp              = *fp;
                    *fp             = sp->next_link;
                    sp->next_link   = nullptr;
                    sp->in_freelist = false;
                    break;
                }
            }
        }
        if (!sp) {
            uint16_t idx = p.next_slab_idx++;
            if (idx == 0u) idx = p.next_slab_idx++;
            slab = allocate_slab(pid, idx);
            if (!slab) {
                slot->next_free  = p.unit_free_head;
                p.unit_free_head = slot;
                return nullptr;
            }
            slab->next_slab = p.slab_head;
            p.slab_head     = slab;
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
            if (slab->custom_trampoline) {
                slab->custom_trampoline = false;
                restore_tramp           = true;
            }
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
        ok = build_deopt_slab_trampoline(host_arch(), tramp) != 0u
             && write_slab_bytes(*slab, 0u, tramp, sizeof(tramp));
    }
    for (uint32_t rel : art->tramp_relocs) {
        if (!ok) break;
        const size_t  poff      = entry_off + rel;
        const int64_t p_in_slab = static_cast<int64_t>(off + poff);
        if (art->arch == TargetArch::ARM64) {
            const int64_t dw = (-p_in_slab) / 4;
            if ((p_in_slab & 3) != 0 || dw < -(1LL << 25) || dw >= (1LL << 25)) {
                ok = false;
                break;
            }
            uint32_t w = 0;
            std::memcpy(&w, stage + poff, 4);
            w = (w & 0xFC000000u) | (uint32_t(int32_t(dw)) & 0x03FFFFFFu);
            std::memcpy(stage + poff, &w, 4);
        } else {
            const int64_t delta = -(p_in_slab + 4);
            if (delta < INT32_MIN || delta > INT32_MAX) {
                ok = false;
                break;
            }
            const auto disp = static_cast<int32_t>(delta);
            std::memcpy(stage + poff, &disp, 4);
        }
    }
    if (ok) ok = write_slab_bytes(*slab, off, stage, alloc_bytes);
    if (!ok) {
        code_slab* retired = nullptr;
        {
            std::lock_guard<std::mutex> lk(p.mu);
            if (slot->uses_slab_trampoline && slab->trampoline_live_units)
                --slab->trampoline_live_units;
            slot->uses_slab_trampoline = false;
            release_subpage_locked(p, *slab, sp->idx, retired);
            slot->next_free  = p.unit_free_head;
            p.unit_free_head = slot;
        }
        if (retired) destroy_slab(retired);
        return nullptr;
    }

    compiled_unit& u  = slot->unit;
    uint32_t       ep = u.unit_epoch.load(std::memory_order_relaxed) + 1u;
    if (ep == 0u) ep = 1u;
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
    u.sym_record_id          = register_sym_record(
        {reinterpret_cast<uintptr_t>(u.entry_ptrs[0]),
         reinterpret_cast<uintptr_t>(u.entry_ptrs[0]) + art->code_size(),
         spec.symbol_name,
         spec.filename,
         spec.pc_locs,
         spec.prim_locs,
         spec.epilogue_offset,
         spec.prologue_bytes,
         spec.epilogue_bytes}
    );
    {
        std::lock_guard<std::mutex> lk(p.mu);
        ++p.unit_allocs;
    }
    u.unit_epoch.store(ep, std::memory_order_release);
    u.pin_count.store(1u, std::memory_order_release);
    return &u;
}

}   // namespace v16::substrate
