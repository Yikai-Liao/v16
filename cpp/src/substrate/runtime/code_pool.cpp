// SPDX-License-Identifier: MIT
#include "substrate/runtime/code_pool.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <span>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>

#include "substrate/prim/ir.hpp"

#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sys/syscall.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#endif

extern "C" void __register_frame(const void* fde_or_section);
extern "C" void __deregister_frame(const void* fde_or_section);

namespace v16::substrate {

namespace {

inline constexpr uint32_t SUBPAGES_PER_SLAB  = CODE_SLAB_BYTES / CODE_SUBPAGE_BYTES;
inline constexpr size_t   MAX_IDLE_SLABS     = 1u;
inline constexpr size_t   UNIT_HEADER_BATCH  = 256u;
inline constexpr uint32_t INVALID_SUBPAGE    = 0xFFFFFFFFu;
static_assert(CODE_SLAB_BYTES % CODE_SUBPAGE_BYTES == 0u);
static_assert(SUBPAGES_PER_SLAB == 32u);

[[nodiscard]] constexpr size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

[[nodiscard]] constexpr uint32_t subpage_base_used(uint32_t idx) noexcept {
    return (idx == 0u) ? SLAB_TRAMPOLINE_BYTES : 0u;
}

size_t host_page_size() noexcept {
    static const size_t PAGE = []() noexcept {
        const long p = ::sysconf(_SC_PAGESIZE);
        return p > 0 ? static_cast<size_t>(p) : 4096u;
    }();
    return PAGE;
}

#if defined(__APPLE__) && defined(__aarch64__)
struct jit_write_guard {
    jit_write_guard() noexcept { ::pthread_jit_write_protect_np(0); }
    ~jit_write_guard() noexcept { ::pthread_jit_write_protect_np(1); }
    jit_write_guard(const jit_write_guard&) = delete;
    jit_write_guard& operator=(const jit_write_guard&) = delete;
};
#endif

void flush_icache(void* addr, size_t bytes) noexcept {
    if (bytes == 0) return;
#if defined(__APPLE__) && defined(__aarch64__)
    ::sys_icache_invalidate(addr, bytes);
#else
    auto* p = static_cast<char*>(addr);
    __builtin___clear_cache(p, p + bytes);
#endif
}

// 64-byte DWARF .eh_frame CIE + FDE + 0-terminator record covering one 2 MiB code_slab.
// Encodes canonical top-of-frame CFA = fp + 16 (saved FP at CFA - 16, saved LR/RIP at CFA - 8).
struct alignas(8) eh_frame_record {
    uint32_t cie_len;
    uint32_t cie_id;
    uint8_t  cie_body[16];
    uint32_t fde_len;
    uint32_t cie_ptr;
    uint64_t pc_begin;
    uint64_t pc_range;
    uint8_t  fde_tail[8];
    uint32_t terminator;
    uint32_t pad;
};
static_assert(sizeof(eh_frame_record) == 64, "eh_frame_record must be 64 bytes");
static_assert(offsetof(eh_frame_record, pc_begin) == 32, "pc_begin must stay 8B-aligned");

void init_eh_frame(eh_frame_record& rec, const uint8_t* rx_base, size_t bytes) noexcept {
    std::memset(&rec, 0, sizeof(rec));
    rec.cie_len = 20u;
    rec.cie_id  = 0u;
#if defined(__aarch64__)
    const uint8_t cie_bytes[16] = {
        1u, 'z', 'R', 0u,
        4u,    // code_align = 4
        0x78u, // data_align = -8 (SLEB128)
        30u,   // return_address_register = x30 (LR)
        1u,    // augmentation data len = 1
        0x00u, // DW_EH_PE_absptr
        0x0cu, 29u, 16u,      // DW_CFA_def_cfa: x29 + 16
        0x80u | 29u, 2u,      // DW_CFA_offset: x29 at CFA - 16
        0x80u | 30u, 1u,      // DW_CFA_offset: x30 at CFA - 8
    };
#else
    const uint8_t cie_bytes[16] = {
        1u, 'z', 'R', 0u,
        1u,    // code_align = 1
        0x78u, // data_align = -8 (SLEB128)
        16u,   // return_address_register = rip
        1u,    // augmentation data len = 1
        0x00u, // DW_EH_PE_absptr
        0x0cu, 6u, 16u,       // DW_CFA_def_cfa: rbp + 16
        0x80u | 6u, 2u,       // DW_CFA_offset: rbp at CFA - 16
        0x80u | 16u, 1u,      // DW_CFA_offset: rip at CFA - 8
    };
#endif
    std::memcpy(rec.cie_body, cie_bytes, sizeof(cie_bytes));
    rec.fde_len  = 28u;
    rec.cie_ptr  = 28u; // &cie_ptr (+28) - 28 == &cie_len (+0)
    rec.pc_begin = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rx_base));
    rec.pc_range = static_cast<uint64_t>(bytes);
    rec.fde_tail[0] = 0u; // augmentation data len = 0, followed by 7 DW_CFA_nop (0)
    rec.terminator  = 0u;
}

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
    uint32_t      idx{0};
    uint32_t      used{0};
    uint32_t      live_allocs{0};
    bool          in_freelist{false};
    bool          in_prof_quarantine{false};
    bool          poisoned{false};
    code_subpage* next_link{nullptr};
};

struct code_slab {
    uint8_t*        rx_base{nullptr};
    size_t          cap{0};
    pid_t           owner_pid{0};
    int             memfd{-1};
    uint16_t        slab_idx{0};
    bool            eh_registered{false};
    bool            custom_trampoline{false};
    uint32_t        trampoline_live_units{0};
    uint32_t        total_live_allocs{0};
    uint32_t        quarantined_subpages{0};
    std::mutex      rw_mu;
    eh_frame_record eh_frame{};
    code_subpage    subpages[SUBPAGES_PER_SLAB]{};
    code_slab*      next_slab{nullptr};
};

struct unit_slot {
    compiled_unit unit{};
    unit_slot*    next_free{nullptr};
    code_slab*    slab{nullptr};
    uint32_t      subpage_idx{INVALID_SUBPAGE};
    uint32_t      alloc_offset{0};
    uint32_t      alloc_bytes{0};
    bool          uses_slab_trampoline{false};
    uint32_t      extra_sym_ids[MAX_UNIT_ENTRIES - 1u]{};
    void*         dedicated_rx{nullptr};
    size_t        dedicated_cap{0};
    int           dedicated_memfd{-1};
};
static_assert(std::is_standard_layout_v<compiled_unit>, "compiled_unit must be standard-layout");
static_assert(std::is_standard_layout_v<unit_slot>, "unit_slot must be standard-layout");

extern "C" void v16_run_deopt_spill_trampoline(const uint8_t* meta_ptr,
                                                uint32_t plan_idx,
                                                const uint64_t* reg_dump,
                                                const uint8_t* frame_base) noexcept {
    if (!meta_ptr || !reg_dump || !frame_base) return;
    deopt_meta_header hdr{};
    std::memcpy(&hdr, meta_ptr, sizeof(hdr));
    if (hdr.spill_fn_addr == 0ULL || plan_idx >= hdr.site_count) return;

    const uint8_t* site_base = meta_ptr + sizeof(deopt_meta_header);
    deopt_meta_site site{};
    std::memcpy(&site, site_base + static_cast<size_t>(plan_idx) * sizeof(deopt_meta_site),
                sizeof(site));

    const uint8_t* bind_base =
        site_base + static_cast<size_t>(hdr.site_count) * sizeof(deopt_meta_site);

    constexpr uint32_t STACK_DEOPT_SLOTS = 256u;
    v16_val_slot inline_slots[STACK_DEOPT_SLOTS];
    size_t mapped_bytes = 0u;
    v16_val_slot* live_slots = nullptr;
    if (site.spill_len > 0u) {
        if (site.spill_len <= STACK_DEOPT_SLOTS) {
            std::memset(inline_slots, 0,
                        static_cast<size_t>(site.spill_len) * sizeof(v16_val_slot));
            live_slots = inline_slots;
        } else {
            mapped_bytes = align_up(static_cast<size_t>(site.spill_len) * sizeof(v16_val_slot),
                                    host_page_size());
            void* mem = ::mmap(nullptr, mapped_bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mem == MAP_FAILED) return;
            live_slots = static_cast<v16_val_slot*>(mem);
        }
    }
    struct mmap_slot_guard {
        v16_val_slot* ptr;
        size_t        bytes;
        ~mmap_slot_guard() noexcept {
            if (bytes > 0u && ptr != nullptr) (void)::munmap(ptr, bytes);
        }
    } slot_guard{live_slots, mapped_bytes};

    const bool is_x64 = (hdr.is_x86_64 != 0u);
    const size_t fpr_base = is_x64 ? 16u : 32u;
    for (uint16_t i = 0u; i < site.binding_count; ++i) {
        deopt_meta_binding mb{};
        std::memcpy(&mb,
                    bind_base + (static_cast<size_t>(site.binding_offset) + i) *
                                    sizeof(deopt_meta_binding),
                    sizeof(mb));
        if (!live_slots || mb.slot_idx >= site.spill_len) continue;
        uint64_t raw_bits = 0ULL;
        switch (static_cast<deopt_loc_kind>(mb.loc_kind)) {
            case deopt_loc_kind::gpr:
                raw_bits = reg_dump[static_cast<uint32_t>(mb.byte_off) & 31u];
                break;
            case deopt_loc_kind::fpr:
                raw_bits = reg_dump[fpr_base + (static_cast<uint32_t>(mb.byte_off) & 31u)];
                break;
            case deopt_loc_kind::spill_slot: {
                const uint8_t* sp_addr = is_x64
                    ? (frame_base - (hdr.spill_bias + mb.byte_off))
                    : (frame_base + (hdr.spill_bias + mb.byte_off));
                std::memcpy(&raw_bits, sp_addr, sizeof(raw_bits));
                break;
            }
            case deopt_loc_kind::const_bits:
                raw_bits = mb.imm_bits;
                break;
            case deopt_loc_kind::frame_addr:
                raw_bits = static_cast<uint64_t>(
                    reinterpret_cast<uintptr_t>(frame_base + mb.byte_off));
                break;
        }
        const auto rep = static_cast<prim::val_rep>(mb.rep_tag);
        if (rep == prim::val_rep::f32) {
            const float fv = static_cast<float>(std::bit_cast<double>(raw_bits));
            live_slots[mb.slot_idx].u64 = std::bit_cast<uint32_t>(fv);
        } else {
            live_slots[mb.slot_idx].u64 = raw_bits;
        }
    }

    auto* ctx = reinterpret_cast<void*>(static_cast<uintptr_t>(hdr.spill_ctx_addr));
    if ((hdr.frame_flags & DEOPT_FRAME_SPILL_V2) != 0u) {
        void* host_res = (hdr.frame_flags & DEOPT_FRAME_HAS_HOST_RES) ?
                             const_cast<uint8_t*>(frame_base + hdr.host_res_off) :
                             nullptr;
        void* call_out = nullptr;
        if (hdr.frame_flags & DEOPT_FRAME_HAS_OUT_PTR) {
            std::memcpy(&call_out, frame_base + hdr.out_ptr_home_off, sizeof(call_out));
        }
        deopt_spill_frame frame{
            live_slots,
            frame_base,
            host_res,
            call_out,
            site.cp_id,
            site.fault_kind,
            site.spill_len,
            0u
        };
        auto fn
            = reinterpret_cast<deopt_frame_spill_cb_t>(static_cast<uintptr_t>(hdr.spill_fn_addr));
        (void)fn(&frame, ctx);
    } else {
        using spill_cb_t = int32_t (*)(uint32_t, uint32_t, const v16_val_slot*, uint32_t, void*);
        auto fn          = reinterpret_cast<spill_cb_t>(static_cast<uintptr_t>(hdr.spill_fn_addr));
        (void)fn(site.cp_id, site.fault_kind, live_slots, site.spill_len, ctx);
    }
}

void fill_trap_bytes(uint8_t* dst, size_t bytes) noexcept {
#if defined(__aarch64__)
    const uint32_t udf_dead = 0x0000DEADu; // ARM64 UDF #0xdead -> deterministic SIGILL
    size_t off = 0;
    for (; off + 4u <= bytes; off += 4u) std::memcpy(dst + off, &udf_dead, 4u);
    if (off < bytes) std::memset(dst + off, 0, bytes - off);
#else
    for (size_t off = 0; off < bytes; ++off) {
        dst[off] = ((off & 1u) == 0u) ? 0x0Fu : 0x0Bu; // x86-64 ud2 -> deterministic SIGILL
    }
#endif
}

#if defined(__linux__)
bool pwrite_all(int fd, const uint8_t* src, size_t bytes, size_t offset) noexcept {
    size_t written = 0;
    while (written < bytes) {
        const ssize_t n = ::pwrite(fd, src + written, bytes - written,
                                   static_cast<off_t>(offset + written));
        if (n > 0) {
            written += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}
#endif

bool write_slab_bytes(code_slab& slab, size_t off_in_slab, const uint8_t* src,
                      size_t bytes) noexcept {
    if (bytes == 0) return true;
    uint8_t* rx_dst = slab.rx_base + off_in_slab;
#if defined(__APPLE__) && defined(__aarch64__)
    {
        jit_write_guard guard;
        std::memcpy(rx_dst, src, bytes);
    }
    flush_icache(rx_dst, bytes);
    return true;
#elif defined(__APPLE__)
    const size_t pg = host_page_size();
    const size_t pg_off = off_in_slab & ~(pg - 1u);
    const size_t pg_len = align_up((off_in_slab - pg_off) + bytes, pg);
    std::lock_guard<std::mutex> rw_lk(slab.rw_mu);
    if (::mprotect(slab.rx_base + pg_off, pg_len, PROT_READ | PROT_WRITE) != 0) return false;
    std::memcpy(rx_dst, src, bytes);
    flush_icache(rx_dst, bytes);
    if (::mprotect(slab.rx_base + pg_off, pg_len, PROT_READ | PROT_EXEC) != 0) {
        (void)::mprotect(slab.rx_base + pg_off, pg_len, PROT_NONE);
        return false;
    }
    return true;
#elif defined(__linux__)
    if (slab.memfd < 0 || !pwrite_all(slab.memfd, src, bytes, off_in_slab)) return false;
    flush_icache(rx_dst, bytes);
    return true;
#else
    (void)slab;
    (void)rx_dst;
    (void)src;
    return false;
#endif
}

void poison_subpage(code_slab& slab, code_subpage& sp) noexcept {
    const size_t base_off =
        static_cast<size_t>(sp.idx) * CODE_SUBPAGE_BYTES + subpage_base_used(sp.idx);
    const size_t len = CODE_SUBPAGE_BYTES - subpage_base_used(sp.idx);
    uint8_t* rx_dst = slab.rx_base + base_off;
#if defined(__APPLE__) && defined(__aarch64__)
    {
        jit_write_guard guard;
        fill_trap_bytes(rx_dst, len);
    }
    flush_icache(rx_dst, len);
#elif defined(__linux__)
    if (sp.idx > 0u) {
        (void)::mprotect(slab.rx_base + static_cast<size_t>(sp.idx) * CODE_SUBPAGE_BYTES,
                         CODE_SUBPAGE_BYTES, PROT_NONE);
    } else {
        alignas(64) uint8_t trap_page[4096];
        fill_trap_bytes(trap_page, sizeof(trap_page));
        size_t rem = len;
        size_t cur = base_off;
        while (rem > 0) {
            const size_t chunk = std::min<size_t>(rem, sizeof(trap_page));
            (void)pwrite_all(slab.memfd, trap_page, chunk, cur);
            cur += chunk;
            rem -= chunk;
        }
        flush_icache(rx_dst, len);
        const size_t pg = host_page_size();
        if (pg < CODE_SUBPAGE_BYTES) {
            (void)::mprotect(slab.rx_base + pg, CODE_SUBPAGE_BYTES - pg, PROT_NONE);
        }
    }
#elif defined(__APPLE__)
    const size_t pg = host_page_size();
    if (sp.idx > 0u) {
        std::lock_guard<std::mutex> rw_lk(slab.rw_mu);
        (void)::mprotect(slab.rx_base + static_cast<size_t>(sp.idx) * CODE_SUBPAGE_BYTES,
                         CODE_SUBPAGE_BYTES, PROT_NONE);
    } else if (pg < CODE_SUBPAGE_BYTES) {
        std::lock_guard<std::mutex> rw_lk(slab.rw_mu);
        (void)::mprotect(slab.rx_base + pg, CODE_SUBPAGE_BYTES - pg, PROT_NONE);
    }
#endif
    sp.poisoned = true;
}

void destroy_slab(code_slab* slab) noexcept {
    if (!slab) return;
    if (slab->eh_registered && slab->owner_pid == ::getpid()) {
#if defined(__APPLE__) || defined(__linux__)
        __deregister_frame(eh_register_handle(slab->eh_frame));
#endif
        slab->eh_registered = false;
    }
    if (slab->rx_base && slab->cap) (void)::munmap(slab->rx_base, slab->cap);
    if (slab->memfd >= 0) (void)::close(slab->memfd);
    slab->~code_slab();
    (void)::munmap(slab, align_up(sizeof(code_slab), host_page_size()));
}

struct pool_state {
    std::mutex              mu;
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
        sp.next_link = free_head;
        sp.in_freelist = true;
        free_head = &sp;
    }

    void push_prof_quarantine(code_subpage& sp) noexcept {
        sp.next_link = prof_quarantine_head;
        sp.in_prof_quarantine = true;
        prof_quarantine_head = &sp;
        ++quarantined_subpages;
        ++sp.owner->quarantined_subpages;
    }

    unit_slot* alloc_unit_slot_locked() noexcept {
        if (!unit_free_head) {
            const size_t map_bytes =
                align_up(UNIT_HEADER_BATCH * sizeof(unit_slot), host_page_size());
            void* mem = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mem == MAP_FAILED) return nullptr;
            auto* arr = static_cast<unit_slot*>(mem);
            const size_t count = map_bytes / sizeof(unit_slot);
            for (size_t i = count; i-- > 0;) {
                new (&arr[i]) unit_slot();
                arr[i].next_free = unit_free_head;
                unit_free_head = &arr[i];
            }
        }
        unit_slot* s = unit_free_head;
        unit_free_head = s->next_free;
        s->next_free = nullptr;
        return s;
    }

    code_slab* find_slab_by_idx_locked(uint16_t idx) const noexcept {
        for (code_slab* s = slab_head; s; s = s->next_slab) {
            if (s->slab_idx == idx) return s;
        }
        return nullptr;
    }

    code_slab* maybe_extract_idle_slab_locked(code_slab* candidate) noexcept {
        if (!candidate || candidate->total_live_allocs != 0u ||
            candidate->quarantined_subpages != 0u || active_slabs <= MAX_IDLE_SLABS) {
            return nullptr;
        }
        if (cur_subpage && cur_subpage->owner == candidate) cur_subpage = nullptr;
        code_subpage** fp = &free_head;
        while (*fp) {
            if ((*fp)->owner == candidate) {
                code_subpage* rem = *fp;
                *fp = rem->next_link;
                rem->next_link = nullptr;
                rem->in_freelist = false;
            } else {
                fp = &(*fp)->next_link;
            }
        }
        code_slab** sp = &slab_head;
        while (*sp) {
            if (*sp == candidate) {
                *sp = candidate->next_slab;
                candidate->next_slab = nullptr;
                --active_slabs;
                return candidate;
            }
            sp = &(*sp)->next_slab;
        }
        return nullptr;
    }

    void detach_inherited_slabs_on_fork_locked(pid_t cur_pid) noexcept {
        cur_subpage = nullptr;
        free_head = nullptr;
        prof_quarantine_head = nullptr;
        slab_head = nullptr;
        active_slabs = 0;
        quarantined_subpages = 0;
        pool_pid = cur_pid;
    }

    ~pool_state() {
        destroyed.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mu);
        cur_subpage = nullptr;
        free_head = nullptr;
        prof_quarantine_head = nullptr;
        while (slab_head) {
            code_slab* s = slab_head;
            slab_head = s->next_slab;
            destroy_slab(s);
        }
        active_slabs = 0;
    }
};

pool_state& get_pool() noexcept {
    static pool_state st;
    return st;
}

#if defined(__APPLE__) || defined(__linux__)
void ensure_fork_guards() noexcept {
    static std::once_flag once;
    std::call_once(once, []() {
        (void)get_pool();
        ::pthread_atfork(
            +[]() { get_pool().mu.lock(); },
            +[]() { get_pool().mu.unlock(); },
            +[]() { get_pool().mu.unlock(); });
    });
}
#endif

code_slab* allocate_slab(pid_t pid, uint16_t slab_idx) noexcept {
    const size_t meta_bytes = align_up(sizeof(code_slab), host_page_size());
    void* meta_mem = ::mmap(nullptr, meta_bytes, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (meta_mem == MAP_FAILED) return nullptr;

    void* rx = MAP_FAILED;
    int memfd = -1;
#if defined(__APPLE__) && defined(__aarch64__)
    rx = ::mmap(nullptr, CODE_SLAB_BYTES, PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
#elif defined(__APPLE__)
    rx = ::mmap(nullptr, CODE_SLAB_BYTES, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
#elif defined(__linux__) && defined(SYS_memfd_create)
    memfd = static_cast<int>(::syscall(SYS_memfd_create, "v16_code_slab", MFD_CLOEXEC));
    if (memfd >= 0) {
        if (::ftruncate(memfd, static_cast<off_t>(CODE_SLAB_BYTES)) == 0) {
            rx = ::mmap(nullptr, CODE_SLAB_BYTES, PROT_READ | PROT_EXEC, MAP_SHARED, memfd, 0);
        }
        if (rx == MAP_FAILED) {
            (void)::close(memfd);
            memfd = -1;
        }
    }
#endif
    if (rx == MAP_FAILED) {
        (void)::munmap(meta_mem, meta_bytes);
        return nullptr;
    }

    auto* slab = new (meta_mem) code_slab();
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

    // Seed offset-0 256 B shared deopt spill trampoline.
    alignas(64) uint8_t tramp_init[SLAB_TRAMPOLINE_BYTES];
    if (build_deopt_slab_trampoline(host_arch(), tramp_init) == 0u ||
        !write_slab_bytes(*slab, 0u, tramp_init, sizeof(tramp_init))) {
        destroy_slab(slab);
        return nullptr;
    }

    init_eh_frame(slab->eh_frame, slab->rx_base, CODE_SLAB_BYTES);
#if defined(__APPLE__) || defined(__linux__)
    __register_frame(eh_register_handle(slab->eh_frame));
    slab->eh_registered = true;
#endif
    return slab;
}

struct bundle_layout {
    size_t total_bytes{0};
    size_t total_code_bytes{0};
    bool   needs_slab_trampoline{false};
    size_t buf_off[MAX_UNIT_ENTRIES]{};
    size_t entry_off[MAX_UNIT_ENTRIES]{};
};

bool validate_and_plan_bundle(std::span<const code_entry_spec> entries,
                              bundle_layout& out) noexcept {
    if (entries.empty() || entries.size() > MAX_UNIT_ENTRIES) return false;
    const TargetArch host = host_arch();

    size_t cur = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const CompiledArtifact* art = entries[i].artifact;
        if (!art || !art->ok() || art->arch != host || art->raw_buffer.empty()) return false;
        if (art->entry_offset > art->raw_buffer.size()) return false;
        const size_t pad = (64u - ((cur + art->entry_offset) & 63u)) & 63u;
        out.buf_off[i] = cur + pad;
        out.entry_off[i] = out.buf_off[i] + art->entry_offset;
        cur = out.buf_off[i] + art->raw_buffer.size();
        out.total_code_bytes += art->code_size();
    }
    out.total_bytes = (cur + 63u) & ~size_t(63u);

    for (size_t i = 0; i < entries.size(); ++i) {
        const CompiledArtifact& art = *entries[i].artifact;
        for (const auto& rel : art.bundle_relocs) {
            if (static_cast<size_t>(art.entry_offset) +
                static_cast<size_t>(rel.code_offset) + 4u > art.raw_buffer.size()) {
                return false;
            }
            if (rel.target_idx == SLAB_TRAMPOLINE_TARGET) {
                out.needs_slab_trampoline = true;
                continue;
            }
            if (rel.target_idx >= entries.size()) return false;
            const intptr_t patch_off = static_cast<intptr_t>(out.entry_off[i] + rel.code_offset);
            const intptr_t tgt_off = static_cast<intptr_t>(out.entry_off[rel.target_idx]);
            if (rel.kind == BundleRelocKind::Arm64Branch26) {
                const intptr_t delta = tgt_off - patch_off;
                if ((delta & 3) != 0) return false;
                const intptr_t dw = delta / 4;
                if (dw < -(1 << 25) || dw >= (1 << 25)) return false;
            } else {
                const intptr_t delta = tgt_off - (patch_off + 4);
                if (delta < INT32_MIN || delta > INT32_MAX) return false;
            }
        }
    }
    return true;
}

bool write_and_relocate_bundle(uint8_t* rw_dst, std::span<const code_entry_spec> entries,
                               const bundle_layout& layout, size_t off_in_slab) noexcept {
    for (size_t i = 0; i < entries.size(); ++i) {
        const CompiledArtifact& art = *entries[i].artifact;
        std::memcpy(rw_dst + layout.buf_off[i], art.raw_buffer.data(), art.raw_buffer.size());
    }
    for (size_t i = 0; i < entries.size(); ++i) {
        const CompiledArtifact& art = *entries[i].artifact;
        for (const auto& rel : art.bundle_relocs) {
            const size_t patch_off = layout.entry_off[i] + rel.code_offset;
            const intptr_t patch_in_slab = static_cast<intptr_t>(off_in_slab + patch_off);
            const intptr_t tgt_in_slab = (rel.target_idx == SLAB_TRAMPOLINE_TARGET)
                ? intptr_t{0}
                : static_cast<intptr_t>(off_in_slab + layout.entry_off[rel.target_idx]);
            if (rel.kind == BundleRelocKind::Arm64Branch26) {
                const intptr_t delta = tgt_in_slab - patch_in_slab;
                if ((delta & 3) != 0) return false;
                const intptr_t dw_wide = delta / 4;
                if (dw_wide < -(1 << 25) || dw_wide >= (1 << 25)) return false;
                const auto dw = static_cast<int32_t>(dw_wide);
                uint32_t w = 0;
                std::memcpy(&w, rw_dst + patch_off, 4);
                w = (w & 0xFC000000u) | (static_cast<uint32_t>(dw) & 0x03FFFFFFu);
                std::memcpy(rw_dst + patch_off, &w, 4);
            } else {
                const intptr_t delta = tgt_in_slab - (patch_in_slab + 4);
                if (delta < INT32_MIN || delta > INT32_MAX) return false;
                const auto disp = static_cast<int32_t>(delta);
                std::memcpy(rw_dst + patch_off, &disp, 4);
            }
        }
    }
    return true;
}

void release_subpage_locked(pool_state& p, code_slab& slab, uint32_t sp_idx,
                            code_slab*& out_retired_slab) noexcept {
    if (sp_idx >= SUBPAGES_PER_SLAB) return;
    code_subpage& sp = slab.subpages[sp_idx];
    if (sp.live_allocs == 0u) return;
    --sp.live_allocs;
    if (slab.total_live_allocs > 0u) --slab.total_live_allocs;

    if (sp.live_allocs == 0u) {
        if (p.cur_subpage == &sp) p.cur_subpage = nullptr;
        if (p.mode.load(std::memory_order_acquire) == alloc_mode::quarantine_poison) {
            poison_subpage(slab, sp);
            ++p.quarantined_subpages;
            ++slab.quarantined_subpages;
        } else if (p.prof_quarantine.load(std::memory_order_acquire)) {
            if (!sp.in_prof_quarantine) p.push_prof_quarantine(sp);
        } else {
            sp.used = subpage_base_used(sp.idx);
            ++p.recycled_subpages;
            if (!sp.in_freelist) p.push_free(sp);
        }
    }
    out_retired_slab = p.maybe_extract_idle_slab_locked(&slab);
}

} // namespace

void set_alloc_mode(alloc_mode mode) noexcept {
#if defined(__APPLE__) || defined(__linux__)
    ensure_fork_guards();
#endif
    auto& p = get_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    p.mode.store(mode, std::memory_order_release);
    if (mode == alloc_mode::quarantine_poison) p.cur_subpage = nullptr;
}

alloc_mode get_alloc_mode() noexcept {
    return get_pool().mode.load(std::memory_order_acquire);
}

void set_profile_quarantine(bool active) noexcept {
#if defined(__APPLE__) || defined(__linux__)
    ensure_fork_guards();
#endif
    auto& p = get_pool();
    code_slab* retired_list = nullptr;
    {
        std::lock_guard<std::mutex> lk(p.mu);
        p.prof_quarantine.store(active, std::memory_order_release);
        if (!active) {
            while (p.prof_quarantine_head) {
                code_subpage* sp = p.prof_quarantine_head;
                p.prof_quarantine_head = sp->next_link;
                sp->next_link = nullptr;
                sp->in_prof_quarantine = false;
                if (p.quarantined_subpages > 0u) --p.quarantined_subpages;
                if (sp->owner->quarantined_subpages > 0u) --sp->owner->quarantined_subpages;
                if (!sp->poisoned && sp->live_allocs == 0u) {
                    sp->used = subpage_base_used(sp->idx);
                    ++p.recycled_subpages;
                    if (!sp->in_freelist) p.push_free(*sp);
                }
                if (code_slab* ret = p.maybe_extract_idle_slab_locked(sp->owner)) {
                    ret->next_slab = retired_list;
                    retired_list = ret;
                }
            }
        }
    }
    while (retired_list) {
        code_slab* next = retired_list->next_slab;
        destroy_slab(retired_list);
        retired_list = next;
    }
}

bool profile_quarantine_active() noexcept {
    return get_pool().prof_quarantine.load(std::memory_order_acquire);
}

uint8_t* slab_trampoline_pc(const compiled_unit* u) noexcept {
    if (!u || u->slab_idx == 0u || !u->subpage_base) return nullptr;
    const auto* slot = reinterpret_cast<const unit_slot*>(u);
    return slot->slab ? slot->slab->rx_base : nullptr;
}

size_t build_deopt_slab_trampoline(
    TargetArch arch, std::span<uint8_t, SLAB_TRAMPOLINE_BYTES> out_buf) noexcept {
    fill_trap_bytes(out_buf.data(), out_buf.size());
    const auto helper_addr =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&v16_run_deopt_spill_trampoline));
    uint8_t* p = out_buf.data();
    size_t pos = 0;

    if (arch == TargetArch::X86_64) {
        auto put = [&](std::initializer_list<uint8_t> bs) noexcept {
            for (uint8_t b : bs) p[pos++] = b;
        };
        put({0x55});                                     // push rbp
        put({0x48, 0x89, 0xE5});                         // mov rbp, rsp
        put({0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00}); // sub rsp, 128 ([rbp-128..rbp) = FPRs)
        for (uint8_t x = 0; x <= 7; ++x) {
            const auto disp8 = static_cast<uint8_t>(static_cast<int8_t>(-128 + x * 8));
            put({0xF2, 0x0F, 0x11, static_cast<uint8_t>(0x45u | (x << 3)), disp8});
        }
        for (uint8_t x = 8; x <= 13; ++x) {
            const auto disp8 = static_cast<uint8_t>(static_cast<int8_t>(-128 + x * 8));
            put({0xF2, 0x44, 0x0F, 0x11, static_cast<uint8_t>(0x45u | ((x & 7u) << 3)), disp8});
        }
        for (int r = 15; r >= 8; --r) {
            put({0x41, static_cast<uint8_t>(0x50 + (r & 7))}); // push r15..r8
        }
        for (int r = 7; r >= 0; --r) {
            put({static_cast<uint8_t>(0x50 + r)});             // push rdi..rax -> rsp = rbp - 256
        }
        put({0x4C, 0x89, 0xDF});                         // mov rdi, r11
        put({0x44, 0x89, 0xD6});                         // mov esi, r10d
        put({0x48, 0x89, 0xE2});                         // mov rdx, rsp (reg_dump[0..31])
        put({0x48, 0x8B, 0x4D, 0x00});                   // mov rcx, [rbp] (unit_rbp)
        put({0x48, 0xB8});                               // movabs rax, helper_addr
        std::memcpy(p + pos, &helper_addr, 8);
        pos += 8;
        put({0xFF, 0xD0});                               // call rax
        put({0x58, 0x59, 0x5A});                         // pop rax; pop rcx; pop rdx
        put({0x48, 0x83, 0xC4, 0x18});                   // add rsp, 24 (skip rbx, rsp, rbp)
        put({0x5E, 0x5F});                               // pop rsi; pop rdi
        put({0x41, 0x58, 0x41, 0x59});                   // pop r8; pop r9
        for (uint8_t x = 0; x <= 7; ++x) {
            const auto disp8 = static_cast<uint8_t>(static_cast<int8_t>(-128 + x * 8));
            put({0xF2, 0x0F, 0x10, static_cast<uint8_t>(0x45u | (x << 3)), disp8});
        }
        for (uint8_t x = 8; x <= 13; ++x) {
            const auto disp8 = static_cast<uint8_t>(static_cast<int8_t>(-128 + x * 8));
            put({0xF2, 0x44, 0x0F, 0x10, static_cast<uint8_t>(0x45u | ((x & 7u) << 3)), disp8});
        }
        put({0xC9, 0xC3});                               // leave; ret
        return (pos <= SLAB_TRAMPOLINE_BYTES) ? pos : 0u;
    }

    auto put32 = [&](uint32_t w) noexcept {
        const uint8_t b[4] = {static_cast<uint8_t>(w), static_cast<uint8_t>(w >> 8),
                              static_cast<uint8_t>(w >> 16), static_cast<uint8_t>(w >> 24)};
        std::memcpy(p + pos, b, 4);
        pos += 4;
    };
    put32(0xA9BF7BFDu); // stp x29, x30, [sp, #-16]!
    put32(0x910003FDu); // mov x29, sp
    put32(0xD10803FFu); // sub sp, sp, #512
    for (uint32_t k = 0; k < 15u; ++k) {
        put32(0xA90003E0u | ((2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    }
    for (uint32_t k = 0; k < 16u; ++k) {
        put32(0x6D0003E0u | ((32u + 2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    }
    put32(0xAA1103E0u); // mov x0, x17
    put32(0x2A1003E1u); // mov w1, w16
    put32(0x910003E2u); // mov x2, sp
    put32(0x910043A3u); // add x3, x29, #16 (unit_sp)
    put32(0xD2800010u | (static_cast<uint32_t>(helper_addr & 0xFFFFu) << 5));
    for (uint32_t hw = 1; hw < 4u; ++hw) {
        const auto chunk = static_cast<uint16_t>((helper_addr >> (hw * 16u)) & 0xFFFFu);
        if (chunk != 0u) {
            put32(0xF2800010u | (hw << 21) | (static_cast<uint32_t>(chunk) << 5));
        }
    }
    put32(0xD63F0200u); // blr x16
    for (uint32_t k = 0; k < 8u; ++k) {
        put32(0xA94003E0u | ((2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    }
    for (uint32_t k : {0u, 1u, 2u, 3u, 9u, 10u, 11u, 12u}) {
        put32(0x6D4003E0u | ((32u + 2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
    }
    put32(0x910003BFu); // mov sp, x29
    put32(0xA8C17BFDu); // ldp x29, x30, [sp], #16
    put32(0xD65F03C0u); // ret
    return (pos <= SLAB_TRAMPOLINE_BYTES) ? pos : 0u;
}

bool install_slab_trampoline(uint16_t slab_idx, std::span<const uint8_t> code) noexcept {
    if (slab_idx == 0u || code.empty() || code.size() > SLAB_TRAMPOLINE_BYTES) return false;
#if defined(__APPLE__) || defined(__linux__)
    ensure_fork_guards();
#endif
    auto& p = get_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    code_slab* slab = p.find_slab_by_idx_locked(slab_idx);
    if (!slab || slab->owner_pid != ::getpid() || slab->trampoline_live_units > 0u) {
        return false;
    }
    alignas(64) uint8_t buf[SLAB_TRAMPOLINE_BYTES];
    fill_trap_bytes(buf, sizeof(buf));
    std::memcpy(buf, code.data(), code.size());
    if (!write_slab_bytes(*slab, 0u, buf, sizeof(buf))) return false;
    slab->custom_trampoline = true;
    return true;
}

code_pool_stats get_code_pool_stats() noexcept {
#if defined(__APPLE__) || defined(__linux__)
    ensure_fork_guards();
#endif
    auto& p = get_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    if (p.pool_pid != 0 && p.pool_pid != ::getpid()) {
        return code_pool_stats{};
    }
    code_pool_stats st{};
    st.subpage_bytes        = CODE_SUBPAGE_BYTES;
    st.active_slabs         = p.active_slabs;
    st.recycled_subpages    = p.recycled_subpages;
    st.quarantined_subpages = p.quarantined_subpages;
    st.unit_allocs          = p.unit_allocs;
    st.unit_reclaims        = p.unit_reclaims;
    st.live_units           = p.unit_allocs - p.unit_reclaims;
    return st;
}

bool attach_callee_dependencies(compiled_unit* caller,
    std::span<compiled_unit* const> callees) noexcept {
    if (!caller || caller->callee_count != 0u || callees.size() > 8u) return false;
    compiled_unit* held[8]{};
    uint32_t epochs[8]{};
    uint8_t count = 0;
    for (compiled_unit* callee : callees) {
        if (!callee || callee == caller) continue;
        bool duplicate = false;
        for (uint8_t i = 0; i < count; ++i) duplicate |= held[i] == callee;
        if (duplicate) continue;
        if (callee->detached.load(std::memory_order_acquire) != 0u) goto rollback;
        uint32_t pins = callee->pin_count.load(std::memory_order_relaxed);
        while (pins != 0u && !callee->pin_count.compare_exchange_weak(
                pins, pins + 1u, std::memory_order_acquire, std::memory_order_relaxed)) {}
        if (pins == 0u || callee->detached.load(std::memory_order_acquire) != 0u) {
            if (pins != 0u) release_unit_pin(callee);
            goto rollback;
        }
        held[count] = callee;
        epochs[count++] = callee->unit_epoch.load(std::memory_order_acquire);
    }
    for (uint8_t i = 0; i < count; ++i) { caller->callees[i] = held[i]; caller->callee_epochs[i] = epochs[i]; }
    caller->callee_count = count;
    return true;
rollback:
    while (count) release_unit_pin(held[--count]);
    return false;
}

bool callees_still_attached(const compiled_unit* caller) noexcept {
    if (!caller) return false;
    for (uint8_t i = 0; i < caller->callee_count; ++i) {
        auto* callee = caller->callees[i];
        if (!callee || callee->detached.load(std::memory_order_acquire) ||
            callee->unit_epoch.load(std::memory_order_acquire) != caller->callee_epochs[i]) return false;
    }
    return true;
}

void release_unit_pin(compiled_unit* u) noexcept {
    if (!u) return;
    const uint32_t prev = u->pin_count.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev != 1u) return;

    // Advance unit_epoch immediately on 1 -> 0 transition so concurrent stale try_pin_unit
    // readers observe the generation bump even before u returns to unit_free_head.
    uint32_t next_ep = u->unit_epoch.load(std::memory_order_relaxed) + 1u;
    if (next_ep == 0u) next_ep = 1u;
    u->unit_epoch.store(next_ep, std::memory_order_release);
    u->detached.store(1u, std::memory_order_release);

    auto* slot = reinterpret_cast<unit_slot*>(u);
    if (u->sym_record_id != 0u) mark_sym_unloaded(u->sym_record_id);
    for (uint32_t sid : slot->extra_sym_ids) {
        if (sid != 0u) mark_sym_unloaded(sid);
    }

    if (u->on_reclaim) {
        unit_reclaim_fn fn = u->on_reclaim;
        void* ctx = u->reclaim_ctx;
        u->on_reclaim  = nullptr;
        u->reclaim_ctx = nullptr;
        fn(ctx);
    }

    auto& p = get_pool();
    if (p.destroyed.load(std::memory_order_acquire)) return;
    compiled_unit* callees[8]{};
    const uint8_t callee_count = u->callee_count;
    for (uint8_t i = 0; i < callee_count; ++i) callees[i] = u->callees[i];
    u->callee_count = 0;
    for (uint8_t i = 0; i < callee_count; ++i) { u->callees[i] = nullptr; u->callee_epochs[i] = 0; }
    for (uint8_t i = 0; i < callee_count; ++i) release_unit_pin(callees[i]);

    void* ded_rx = slot->dedicated_rx;
    size_t ded_cap = slot->dedicated_cap;
    int ded_fd = slot->dedicated_memfd;
    slot->dedicated_rx = nullptr;
    slot->dedicated_cap = 0;
    slot->dedicated_memfd = -1;

    code_slab* retired_slab = nullptr;
    {
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.destroyed.load(std::memory_order_relaxed)) return;
        if (slot->slab && slot->slab->owner_pid == ::getpid() &&
            slot->subpage_idx < SUBPAGES_PER_SLAB) {
            if (slot->uses_slab_trampoline && slot->slab->trampoline_live_units > 0u) {
                --slot->slab->trampoline_live_units;
            }
            release_subpage_locked(p, *slot->slab, slot->subpage_idx, retired_slab);
        }
        slot->uses_slab_trampoline = false;
        slot->slab = nullptr;
        slot->subpage_idx = INVALID_SUBPAGE;
        slot->alloc_offset = 0;
        slot->alloc_bytes = 0;
        for (uint32_t& sid : slot->extra_sym_ids) sid = 0u;
        u->subpage_base = nullptr;
        u->entry_count = 0;
        for (void*& ep : u->entry_ptrs) ep = nullptr;
        if (p.pool_pid == ::getpid()) {
            ++p.unit_reclaims;
        }
        slot->next_free = p.unit_free_head;
        p.unit_free_head = slot;
    }

    if (retired_slab) destroy_slab(retired_slab);
    if (ded_rx && ded_cap) (void)::munmap(ded_rx, ded_cap);
    if (ded_fd >= 0) (void)::close(ded_fd);
}

compiled_unit* acquire_compiled_unit(std::span<const code_entry_spec> entries) noexcept {
    bundle_layout layout{};
    if (!validate_and_plan_bundle(entries, layout)) return nullptr;

#if defined(__APPLE__) || defined(__linux__)
    ensure_fork_guards();
#endif
    const pid_t cur_pid = ::getpid();

    const size_t ded_prefix = layout.needs_slab_trampoline ? SLAB_TRAMPOLINE_BYTES : 0u;
    const size_t max_stage_bytes = ded_prefix + layout.total_bytes;
    constexpr size_t STACK_STAGE_BYTES = 4096u;
    alignas(64) uint8_t stack_stage[STACK_STAGE_BYTES];
    uint8_t* stage_ptr = stack_stage;
    size_t stage_map_bytes = 0;
    if (max_stage_bytes > STACK_STAGE_BYTES) {
        stage_map_bytes = align_up(max_stage_bytes, host_page_size());
        void* mem = ::mmap(nullptr, stage_map_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return nullptr;
        stage_ptr = static_cast<uint8_t*>(mem);
    } else {
        std::memset(stack_stage, 0, max_stage_bytes);
    }
    struct stage_guard {
        uint8_t* ptr;
        size_t   map_bytes;
        ~stage_guard() noexcept {
            if (map_bytes > 0) (void)::munmap(ptr, map_bytes);
        }
    } sg{stage_ptr, stage_map_bytes};

    size_t reserve_bytes = layout.total_bytes;
#if defined(__APPLE__) && !defined(__aarch64__)
    reserve_bytes = align_up(reserve_bytes, host_page_size());
#endif

    auto& p = get_pool();
    unit_slot* slot = nullptr;
    code_slab* slab = nullptr;
    uint32_t sp_idx = INVALID_SUBPAGE;
    size_t off_in_slab = 0;
    uint8_t* rx_dst = nullptr;
    bool first_slab_warm = false;
    bool restore_tramp = false;

    {
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.pool_pid != 0 && p.pool_pid != cur_pid) {
            p.detach_inherited_slabs_on_fork_locked(cur_pid);
        }
        if (p.pool_pid == 0) {
            p.pool_pid = cur_pid;
            first_slab_warm = true;
        }

        slot = p.alloc_unit_slot_locked();
        if (!slot) return nullptr;

        // Allocate from 64 KiB subpage pool whenever bundle fits inside a subpage window
        // and quarantine_poison is not demanding exclusive single-unit subpage isolation.
        const bool exclusive_subpage =
            (p.mode.load(std::memory_order_acquire) == alloc_mode::quarantine_poison);
        if (reserve_bytes <= CODE_SUBPAGE_BYTES) {
            auto sp_compatible = [&](const code_subpage* cand) noexcept {
                return cand != nullptr &&
                       static_cast<size_t>(cand->used) + reserve_bytes <= CODE_SUBPAGE_BYTES &&
                       (!layout.needs_slab_trampoline || !cand->owner->custom_trampoline ||
                        cand->owner->total_live_allocs == 0u);
            };
            code_subpage* sp = exclusive_subpage ? nullptr : p.cur_subpage;
            if (!sp_compatible(sp)) {
                sp = nullptr;
                code_subpage** fp = &p.free_head;
                while (*fp) {
                    if (sp_compatible(*fp)) {
                        sp = *fp;
                        *fp = sp->next_link;
                        sp->next_link = nullptr;
                        sp->in_freelist = false;
                        break;
                    }
                    fp = &(*fp)->next_link;
                }
                if (!sp) {
                    uint16_t sidx = p.next_slab_idx++;
                    if (sidx == 0u) sidx = p.next_slab_idx++;
                    code_slab* fresh = allocate_slab(cur_pid, sidx);
                    if (fresh) {
                        fresh->next_slab = p.slab_head;
                        p.slab_head = fresh;
                        ++p.active_slabs;
                        // Push subpage 0 last so subpages 1..31 (full 64 KiB page-isolated)
                        // serve first, while subpage 0 [256..65536) remains usable after them.
                        p.push_free(fresh->subpages[0]);
                        for (uint32_t i = SUBPAGES_PER_SLAB - 1u; i >= 2u; --i) {
                            p.push_free(fresh->subpages[i]);
                        }
                        sp = &fresh->subpages[1];
                        if (static_cast<size_t>(sp->used) + reserve_bytes > CODE_SUBPAGE_BYTES) {
                            p.push_free(*sp);
                            sp = nullptr;
                        }
                    }
                }
                if (sp && !exclusive_subpage) p.cur_subpage = sp;
            }

            if (sp) {
                slab = sp->owner;
                sp_idx = sp->idx;
                if (layout.needs_slab_trampoline) {
                    slot->uses_slab_trampoline = true;
                    ++slab->trampoline_live_units;
                    if (slab->custom_trampoline) {
                        slab->custom_trampoline = false;
                        restore_tramp = true;
                    }
                }
                off_in_slab = static_cast<size_t>(sp->idx) * CODE_SUBPAGE_BYTES +
                              static_cast<size_t>(sp->used);
                sp->used += static_cast<uint32_t>(reserve_bytes);
                ++sp->live_allocs;
                ++slab->total_live_allocs;
                rx_dst = slab->rx_base + off_in_slab;
            }
        }
    }

    if (first_slab_warm) warm_sym_arena();

    if (rx_dst && slab) {
        alignas(64) uint8_t tramp_init[SLAB_TRAMPOLINE_BYTES];
        const bool tramp_ok = !restore_tramp ||
            (build_deopt_slab_trampoline(host_arch(), tramp_init) > 0u &&
             write_slab_bytes(*slab, 0u, tramp_init, sizeof(tramp_init)));
        if (!tramp_ok ||
            !write_and_relocate_bundle(stage_ptr, entries, layout, off_in_slab) ||
            !write_slab_bytes(*slab, off_in_slab, stage_ptr, layout.total_bytes)) {
            code_slab* retired = nullptr;
            {
                std::lock_guard<std::mutex> lk(p.mu);
                if (slot->uses_slab_trampoline && slab->trampoline_live_units > 0u) {
                    --slab->trampoline_live_units;
                }
                slot->uses_slab_trampoline = false;
                release_subpage_locked(p, *slab, sp_idx, retired);
                slot->next_free = p.unit_free_head;
                p.unit_free_head = slot;
            }
            if (retired) destroy_slab(retired);
            return nullptr;
        }
    } else {
        // Dedicated oversized (> 64 KiB) W^X mapping fallback.
        off_in_slab = ded_prefix;
        if (ded_prefix > 0u) {
            std::span<uint8_t, SLAB_TRAMPOLINE_BYTES> hdr_span(stage_ptr, SLAB_TRAMPOLINE_BYTES);
            if (build_deopt_slab_trampoline(host_arch(), hdr_span) == 0u) {
                std::lock_guard<std::mutex> lk(p.mu);
                slot->next_free = p.unit_free_head;
                p.unit_free_head = slot;
                return nullptr;
            }
        }
        if (!write_and_relocate_bundle(stage_ptr + ded_prefix, entries, layout, off_in_slab)) {
            std::lock_guard<std::mutex> lk(p.mu);
            slot->next_free = p.unit_free_head;
            p.unit_free_head = slot;
            return nullptr;
        }
        const size_t total_ded_bytes = ded_prefix + layout.total_bytes;
        const size_t cap = align_up(total_ded_bytes, host_page_size());
        void* mem = MAP_FAILED;
        int memfd = -1;
#if defined(__APPLE__) && defined(__aarch64__)
        mem = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
        if (mem != MAP_FAILED) {
            {
                jit_write_guard guard;
                std::memcpy(mem, stage_ptr, total_ded_bytes);
            }
            flush_icache(mem, total_ded_bytes);
        }
#elif defined(__linux__) && defined(SYS_memfd_create)
        memfd = static_cast<int>(::syscall(SYS_memfd_create, "v16_oversized_unit", MFD_CLOEXEC));
        if (memfd >= 0 && ::ftruncate(memfd, static_cast<off_t>(cap)) == 0 &&
            pwrite_all(memfd, stage_ptr, total_ded_bytes, 0u)) {
            mem = ::mmap(nullptr, cap, PROT_READ | PROT_EXEC, MAP_SHARED, memfd, 0);
            if (mem != MAP_FAILED) flush_icache(mem, total_ded_bytes);
        }
        if (mem == MAP_FAILED && memfd >= 0) {
            (void)::close(memfd);
            memfd = -1;
        }
#else
        mem = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem != MAP_FAILED) {
            std::memcpy(mem, stage_ptr, total_ded_bytes);
            if (::mprotect(mem, cap, PROT_READ | PROT_EXEC) != 0) {
                (void)::munmap(mem, cap);
                mem = MAP_FAILED;
            } else {
                flush_icache(mem, total_ded_bytes);
            }
        }
#endif
        if (mem == MAP_FAILED) {
            std::lock_guard<std::mutex> lk(p.mu);
            slot->next_free = p.unit_free_head;
            p.unit_free_head = slot;
            return nullptr;
        }
        rx_dst = static_cast<uint8_t*>(mem) + ded_prefix;
        slot->dedicated_rx    = mem;
        slot->dedicated_cap   = cap;
        slot->dedicated_memfd = memfd;
    }

    compiled_unit& u = slot->unit;
    uint32_t next_ep = u.unit_epoch.load(std::memory_order_relaxed) + 1u;
    if (next_ep == 0u) next_ep = 1u;

    slot->slab         = slab;
    slot->subpage_idx  = sp_idx;
    slot->alloc_offset = static_cast<uint32_t>(off_in_slab);
    slot->alloc_bytes  = static_cast<uint32_t>(reserve_bytes);
    for (uint32_t& sid : slot->extra_sym_ids) sid = 0u;

    u.expected_dep_epoch = 0u;
    u.detached.store(0u, std::memory_order_relaxed);
    u.subpage_count = slab ? 1u : 0u;
    u.slab_idx      = slab ? slab->slab_idx : 0u;
    u.subpage_base  = slab ? (slab->rx_base + static_cast<size_t>(sp_idx) * CODE_SUBPAGE_BYTES)
                           : rx_dst;
    u.metrics       = prim::compile_metrics{};
    u.metrics.hot_code_bytes =
        static_cast<uint16_t>(std::min<size_t>(layout.total_code_bytes, UINT16_MAX));
    u.code_bytes    = static_cast<uint32_t>(layout.total_code_bytes);
    u.entry_count   = static_cast<uint8_t>(entries.size());
    u.reclaim_ctx   = nullptr;
    u.on_reclaim    = nullptr;
    u.sym_record_id = 0u;

    for (size_t i = 0; i < entries.size(); ++i) {
        uint8_t* entry_pc = rx_dst + layout.entry_off[i];
        u.entry_ptrs[i] = entry_pc;
        const CompiledArtifact& art = *entries[i].artifact;
        sym_reg_desc sdesc{};
        sdesc.start_pc        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(entry_pc));
        sdesc.end_pc          = sdesc.start_pc + art.code_size();
        sdesc.qualname        = entries[i].symbol_name;
        sdesc.filename        = entries[i].filename;
        sdesc.pc_locs         = entries[i].pc_locs;
        sdesc.prim_locs       = entries[i].prim_locs;
        sdesc.epilogue_offset = entries[i].epilogue_offset;
        sdesc.prologue_bytes  = entries[i].prologue_bytes;
        sdesc.epilogue_bytes  = entries[i].epilogue_bytes;
        const uint32_t sid = register_sym_record(sdesc);
        if (i == 0u) {
            u.sym_record_id = sid;
        } else if (i - 1u < MAX_UNIT_ENTRIES - 1u) {
            slot->extra_sym_ids[i - 1u] = sid;
        }
    }
    for (size_t i = entries.size(); i < MAX_UNIT_ENTRIES; ++i) u.entry_ptrs[i] = nullptr;

    {
        std::lock_guard<std::mutex> lk(p.mu);
        ++p.unit_allocs;
    }
    u.unit_epoch.store(next_ep, std::memory_order_release);
    u.pin_count.store(1u, std::memory_order_release);
    return &u;
}

} // namespace v16::substrate
