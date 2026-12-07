// SPDX-License-Identifier: MIT
#include "substrate/executable_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <sys/ucontext.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sys/syscall.h>
#include <ucontext.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#endif

namespace v16::substrate {

namespace {
inline constexpr size_t K_MAX_CRASH_SYMS = 2048;
inline constexpr size_t K_SLAB_BYTES = 2ULL << 20;
inline constexpr size_t K_SUBPAGES_PER_SLAB = K_SLAB_BYTES / K_CODE_SUBPAGE_BYTES;
inline constexpr size_t K_MAX_IDLE_SLABS = 1;
inline constexpr size_t K_MAX_BUNDLE_ENTRIES = ExecutableCode::kMaxEntries;
static_assert(K_SLAB_BYTES % K_CODE_SUBPAGE_BYTES == 0u);
static_assert(K_SUBPAGES_PER_SLAB == 32u);
} // namespace

struct CodeSubPage {
    ExecutableSlab* owner = nullptr;
    uint32_t idx = 0;
    uint32_t used = 0;
    uint32_t live_allocs = 0;
    bool in_freelist = false;
    CodeSubPage* next_free = nullptr;
};

struct ExecutableSlab {
    uint8_t* rx_base = nullptr;
    size_t cap = 0;
    pid_t owner_pid = 0;
    int memfd = -1;
    bool is_subpaged = false;
    uint32_t total_live_allocs = 0;
    std::mutex rw_mu;
    CodeSubPage subpages[K_SUBPAGES_PER_SLAB]{};
    std::shared_ptr<ExecutableSlab> pool_next;

    ~ExecutableSlab() {
        if (rx_base && cap) ::munmap(rx_base, cap);
        if (memfd >= 0) ::close(memfd);
    }
};

namespace {

struct JitSymEntry {
    uintptr_t start_pc = 0;
    uintptr_t end_pc = 0;
    char name[96]{};
    std::vector<AsmLineRecord> disasm;
};

JitSymEntry g_sym_ring[K_MAX_CRASH_SYMS];
std::atomic<size_t> g_sym_count{0};
std::mutex g_sym_mu;
std::atomic<bool> g_crash_installed{false};

struct PoolState {
    std::mutex mu;
    std::shared_ptr<ExecutableSlab> slab_head;
    CodeSubPage* cur_subpage = nullptr;
    CodeSubPage* free_head = nullptr;
    size_t active_slabs = 0;
    size_t free_subpage_count = 0;
    size_t recycled_subpages = 0;
    size_t total_live_allocs = 0;
    pid_t pool_pid = 0;
    std::atomic<bool> destroyed{false};

    void clear_locked() noexcept {
        cur_subpage = nullptr;
        free_head = nullptr;
        free_subpage_count = 0;
        active_slabs = 0;
        total_live_allocs = 0;
        std::shared_ptr<ExecutableSlab> cur = std::move(slab_head);
        while (cur) {
            std::shared_ptr<ExecutableSlab> nxt = std::move(cur->pool_next);
            cur = std::move(nxt);
        }
    }

    ~PoolState() {
        destroyed.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mu);
        clear_locked();
    }
};

PoolState& pool_state() noexcept {
    static PoolState s;
    return s;
}

bool v16_debug_enabled() noexcept {
    static const bool ENABLED = []() noexcept {
        const char* dbg = std::getenv("V16_DEBUG");
        return dbg && dbg[0] && dbg[0] != '0';
    }();
    return ENABLED;
}

#if defined(__APPLE__) || defined(__linux__)
void ensure_fork_guards() noexcept {
    static std::once_flag once;
    std::call_once(once, []() {
        (void)pool_state();
        ::pthread_atfork(
            +[]() { pool_state().mu.lock(); },
            +[]() { pool_state().mu.unlock(); },
            +[]() {
                // Async-signal-safe child handler: unlock only, keeping parent's `pool_pid` so
                // `reserve_subpage_slot()` detaches parent slabs on first child `materialize()`
                // and `free_subpage()` ignores parent slabs via `slab->owner_pid != ::getpid()`.
                pool_state().mu.unlock();
            });
    });
}
#endif

size_t host_page_size() noexcept {
    static const size_t PG = []() noexcept {
        const long p = ::sysconf(_SC_PAGESIZE);
        return p > 0 ? static_cast<size_t>(p) : 4096u;
    }();
    return PG;
}

#if defined(__APPLE__) && defined(__aarch64__)
struct JitWriteGuard {
    JitWriteGuard() noexcept { ::pthread_jit_write_protect_np(0); }
    ~JitWriteGuard() noexcept { ::pthread_jit_write_protect_np(1); }
    JitWriteGuard(const JitWriteGuard&) = delete;
    JitWriteGuard& operator=(const JitWriteGuard&) = delete;
};
#endif

void dump_pc_context(int fd, const char* tag, uintptr_t pc) noexcept {
    if (!pc) return;
    const size_t n = std::min<size_t>(g_sym_count.load(std::memory_order_acquire), K_MAX_CRASH_SYMS);
    for (size_t i = n; i-- > 0;) {
        const auto& e = g_sym_ring[i];
        if (pc >= e.start_pc && pc < e.end_pc) {
            const uint32_t off = uint32_t(pc - e.start_pc);
            char buf[512];
            int len = std::snprintf(buf, sizeof(buf),
                "  [%s] 0x%llx -> v16::%s + 0x%x (%u bytes)\n",
                tag, (unsigned long long)pc, e.name, off, off);
            if (len > 0) (void)::write(fd, buf, size_t(len));
            for (const auto& d : e.disasm) {
                if (d.code_offset + 16 >= off && d.code_offset <= off + 16) {
                    len = std::snprintf(buf, sizeof(buf), "    %s +0x%04x [py:%u ssa:%u] %-10s %s\n",
                        (d.code_offset == off) ? ">>>" : "   ",
                        d.code_offset, d.py_line, d.ssa_id, d.hex_bytes.c_str(), d.mnemonic.c_str());
                    if (len > 0) (void)::write(fd, buf, size_t(len));
                }
            }
            return;
        }
    }
}

void jit_crash_sigaction(int sig, siginfo_t* info, void* uctx_raw) noexcept {
    char hdr[256];
    const char* sname = (sig == SIGBUS) ? "SIGBUS" : (sig == SIGSEGV ? "SIGSEGV" : "SIGILL");
    const uintptr_t fault_addr = info ? reinterpret_cast<uintptr_t>(info->si_addr) : 0;
    uintptr_t pc = 0, lr = 0, sp = 0, fp = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    if (uctx_raw) {
        auto* uc = static_cast<ucontext_t*>(uctx_raw);
        pc = uc->uc_mcontext->__ss.__pc;
        lr = uc->uc_mcontext->__ss.__lr;
        sp = uc->uc_mcontext->__ss.__sp;
        fp = uc->uc_mcontext->__ss.__fp;
    }
#elif defined(__APPLE__) && defined(__x86_64__)
    if (uctx_raw) {
        auto* uc = static_cast<ucontext_t*>(uctx_raw);
        pc = uc->uc_mcontext->__ss.__rip;
        sp = uc->uc_mcontext->__ss.__rsp;
        fp = uc->uc_mcontext->__ss.__rbp;
    }
#elif defined(__linux__) && defined(__x86_64__)
    if (uctx_raw) {
        auto* uc = static_cast<ucontext_t*>(uctx_raw);
        pc = uintptr_t(uc->uc_mcontext.gregs[REG_RIP]);
        sp = uintptr_t(uc->uc_mcontext.gregs[REG_RSP]);
        fp = uintptr_t(uc->uc_mcontext.gregs[REG_RBP]);
    }
#elif defined(__linux__) && defined(__aarch64__)
    if (uctx_raw) {
        auto* uc = static_cast<ucontext_t*>(uctx_raw);
        pc = uintptr_t(uc->uc_mcontext.pc);
        lr = uintptr_t(uc->uc_mcontext.regs[30]);
        sp = uintptr_t(uc->uc_mcontext.sp);
        fp = uintptr_t(uc->uc_mcontext.regs[29]);
    }
#endif
    const int n = std::snprintf(hdr, sizeof(hdr),
        "\n=== [V16 JIT CRASH DIAGNOSTIC] %s fault_addr=0x%llx pc=0x%llx lr=0x%llx sp=0x%llx fp=0x%llx ===\n",
        sname, (unsigned long long)fault_addr, (unsigned long long)pc,
        (unsigned long long)lr, (unsigned long long)sp, (unsigned long long)fp);
    if (n > 0) (void)::write(STDERR_FILENO, hdr, size_t(n));
    dump_pc_context(STDERR_FILENO, "PC", pc);
    dump_pc_context(STDERR_FILENO, "LR", lr);
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

void init_slab_subpages(ExecutableSlab& slab) noexcept {
    slab.is_subpaged = true;
    for (uint32_t i = 0; i < K_SUBPAGES_PER_SLAB; ++i) {
        slab.subpages[i].owner = &slab;
        slab.subpages[i].idx = i;
        slab.subpages[i].used = 0;
        slab.subpages[i].live_allocs = 0;
        slab.subpages[i].in_freelist = false;
        slab.subpages[i].next_free = nullptr;
    }
}

#if defined(__linux__)
std::shared_ptr<ExecutableSlab> allocate_linux_memfd_slab(size_t min_bytes, pid_t pid) noexcept {
    const size_t pg = host_page_size();
    const size_t cap = std::max<size_t>(K_SLAB_BYTES, (min_bytes + pg - 1u) & ~(pg - 1u));
#if defined(SYS_memfd_create)
    const int fd = static_cast<int>(::syscall(SYS_memfd_create, "v16_jit_slab", MFD_CLOEXEC));
    if (fd >= 0) {
        if (::ftruncate(fd, static_cast<off_t>(cap)) == 0) {
            // Strict W^X: map ONLY `PROT_READ | PROT_EXEC` (zero writable virtual alias!).
            // Code bytes are staged into a private buffer and copied via `pwrite(fd, ...)`,
            // eliminating per-compile `mprotect` VMA splits, page faults, and TLB shootdowns.
            void* rx = ::mmap(nullptr, cap, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
            if (rx != MAP_FAILED) {
                auto slab = std::make_shared<ExecutableSlab>();
                slab->rx_base = static_cast<uint8_t*>(rx);
                slab->cap = cap;
                slab->owner_pid = pid;
                slab->memfd = fd;
                return slab;
            }
        }
        ::close(fd);
    }
#endif
    (void)pid;
    return nullptr;
}
#endif

std::shared_ptr<ExecutableSlab> allocate_subpaged_slab(pid_t pid) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    void* mem = ::mmap(nullptr, K_SLAB_BYTES, PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem == MAP_FAILED) return nullptr;
    auto slab = std::make_shared<ExecutableSlab>();
    slab->rx_base = static_cast<uint8_t*>(mem);
    slab->cap = K_SLAB_BYTES;
    slab->owner_pid = pid;
    init_slab_subpages(*slab);
    return slab;
#elif defined(__APPLE__)
    // macOS x86_64: NEVER allocate RWX; start PROT_NONE and toggle only newly reserved OS pages RW->RX.
    void* mem = ::mmap(nullptr, K_SLAB_BYTES, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return nullptr;
    auto slab = std::make_shared<ExecutableSlab>();
    slab->rx_base = static_cast<uint8_t*>(mem);
    slab->cap = K_SLAB_BYTES;
    slab->owner_pid = pid;
    init_slab_subpages(*slab);
    return slab;
#elif defined(__linux__)
    auto slab = allocate_linux_memfd_slab(K_SLAB_BYTES, pid);
    if (!slab) return nullptr;
    init_slab_subpages(*slab);
    return slab;
#else
    (void)pid;
    return nullptr;
#endif
}

struct BundleLayout {
    size_t total_bytes = 0;
    size_t total_code_bytes = 0;
    size_t buf_off[K_MAX_BUNDLE_ENTRIES]{};
    size_t entry_off[K_MAX_BUNDLE_ENTRIES]{};
};

bool validate_and_plan_bundle(std::span<const CodeEntrySpec> entries, BundleLayout& out) noexcept {
    if (entries.empty() || entries.size() > K_MAX_BUNDLE_ENTRIES) return false;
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
            if (rel.target_idx >= entries.size()) return false;
            if (size_t(art.entry_offset) + size_t(rel.code_offset) + 4u > art.raw_buffer.size()) return false;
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

void write_and_relocate_bundle(uint8_t* rw_dst, std::span<const CodeEntrySpec> entries,
                               const BundleLayout& layout) noexcept {
    for (size_t i = 0; i < entries.size(); ++i) {
        const CompiledArtifact& art = *entries[i].artifact;
        std::memcpy(rw_dst + layout.buf_off[i], art.raw_buffer.data(), art.raw_buffer.size());
    }
    for (size_t i = 0; i < entries.size(); ++i) {
        const CompiledArtifact& art = *entries[i].artifact;
        for (const auto& rel : art.bundle_relocs) {
            const size_t patch_off = layout.entry_off[i] + rel.code_offset;
            const size_t tgt_off = layout.entry_off[rel.target_idx];
            if (rel.kind == BundleRelocKind::Arm64Branch26) {
                const int32_t dw = static_cast<int32_t>(
                    (static_cast<intptr_t>(tgt_off) - static_cast<intptr_t>(patch_off)) / 4);
                uint32_t w = 0;
                std::memcpy(&w, rw_dst + patch_off, 4);
                w = (w & 0xFC000000u) | (static_cast<uint32_t>(dw) & 0x03FFFFFFu);
                std::memcpy(rw_dst + patch_off, &w, 4);
            } else {
                const int32_t disp = static_cast<int32_t>(
                    static_cast<intptr_t>(tgt_off) - static_cast<intptr_t>(patch_off + 4u));
                std::memcpy(rw_dst + patch_off, &disp, 4);
            }
        }
    }
}

void register_symbols(uint8_t* rx_dst, std::span<const CodeEntrySpec> entries,
                      const BundleLayout& layout) {
    std::lock_guard<std::mutex> lk(g_sym_mu);
    for (size_t i = 0; i < entries.size(); ++i) {
        const CompiledArtifact& art = *entries[i].artifact;
        const size_t idx = g_sym_count.load(std::memory_order_relaxed) % K_MAX_CRASH_SYMS;
        auto& se = g_sym_ring[idx];
        se.start_pc = reinterpret_cast<uintptr_t>(rx_dst + layout.entry_off[i]);
        se.end_pc = se.start_pc + art.code_size();
        const size_t nlen = std::min<size_t>(entries[i].symbol_name.size(), sizeof(se.name) - 1);
        std::memcpy(se.name, entries[i].symbol_name.data(), nlen);
        se.name[nlen] = '\0';
        if (entries[i].inspect) [[unlikely]] {
            se.disasm = entries[i].inspect->disasm;
        } else {
            se.disasm.clear();
        }
        g_sym_count.fetch_add(1, std::memory_order_release);
    }
}

std::shared_ptr<ExecutableSlab> find_slab_ref_locked(const PoolState& p, const ExecutableSlab* target) noexcept {
    for (auto cur = p.slab_head; cur; cur = cur->pool_next) {
        if (cur.get() == target) return cur;
    }
    return nullptr;
}

bool reserve_subpage_slot(size_t bytes, pid_t cur_pid, std::shared_ptr<ExecutableSlab>& out_slab,
                          uint32_t& out_sp_idx, size_t& out_off_in_slab) noexcept {
    auto& p = pool_state();
    std::lock_guard<std::mutex> lk(p.mu);
    if (p.pool_pid != 0 && p.pool_pid != cur_pid) {
        p.clear_locked();
    }
    p.pool_pid = cur_pid;

    CodeSubPage* sp = p.cur_subpage;
    if (!sp || size_t(sp->used) + bytes > K_CODE_SUBPAGE_BYTES) {
        if (p.free_head) {
            sp = p.free_head;
            p.free_head = sp->next_free;
            sp->next_free = nullptr;
            sp->in_freelist = false;
            sp->used = 0u;
            --p.free_subpage_count;
            p.cur_subpage = sp;
        } else {
            auto fresh = allocate_subpaged_slab(cur_pid);
            if (!fresh) return false;
            ExecutableSlab* raw_slab = fresh.get();
            fresh->pool_next = std::move(p.slab_head);
            p.slab_head = std::move(fresh);
            ++p.active_slabs;
            // Push subpages [K_SUBPAGES_PER_SLAB - 1 .. 1] onto freelist so subpage 0 is active first.
            for (uint32_t i = uint32_t(K_SUBPAGES_PER_SLAB); i-- > 1u;) {
                CodeSubPage& fsp = raw_slab->subpages[i];
                fsp.next_free = p.free_head;
                fsp.in_freelist = true;
                p.free_head = &fsp;
                ++p.free_subpage_count;
            }
            sp = &raw_slab->subpages[0];
            p.cur_subpage = sp;
        }
    }

    out_slab = find_slab_ref_locked(p, sp->owner);
    if (!out_slab) return false;
    out_sp_idx = sp->idx;
    out_off_in_slab = size_t(sp->idx) * K_CODE_SUBPAGE_BYTES + size_t(sp->used);
    sp->used += static_cast<uint32_t>(bytes);
    ++sp->live_allocs;
    ++out_slab->total_live_allocs;
    ++p.total_live_allocs;
    return true;
}

} // namespace

namespace detail {

void free_subpage(ExecutableSlab* slab, uint32_t subpage_idx) noexcept {
    if (!slab || !slab->is_subpaged || subpage_idx >= K_SUBPAGES_PER_SLAB) return;
    auto& p = pool_state();
    if (p.destroyed.load(std::memory_order_acquire)) return;

    std::shared_ptr<ExecutableSlab> retired_slab;
    {
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.destroyed.load(std::memory_order_relaxed)) return;
        if (slab->owner_pid != ::getpid()) return;

        CodeSubPage& sp = slab->subpages[subpage_idx];
        if (sp.live_allocs == 0u) return;
        --sp.live_allocs;
        if (slab->total_live_allocs > 0u) --slab->total_live_allocs;
        if (p.total_live_allocs > 0u) --p.total_live_allocs;

        if (sp.live_allocs == 0u) {
            sp.used = 0u;
            ++p.recycled_subpages;
            if (p.cur_subpage != &sp && !sp.in_freelist) {
                sp.next_free = p.free_head;
                sp.in_freelist = true;
                p.free_head = &sp;
                ++p.free_subpage_count;
            }
        }

        // Reclaim completely empty excess 2 MiB slabs back to the OS so idle slabs stay bounded.
        if (slab->total_live_allocs == 0u && p.active_slabs > K_MAX_IDLE_SLABS) {
            if (p.cur_subpage && p.cur_subpage->owner == slab) {
                p.cur_subpage = nullptr;
            }
            CodeSubPage** pp = &p.free_head;
            while (*pp) {
                if ((*pp)->owner == slab) {
                    CodeSubPage* rem = *pp;
                    *pp = rem->next_free;
                    rem->next_free = nullptr;
                    rem->in_freelist = false;
                    if (p.free_subpage_count > 0u) --p.free_subpage_count;
                } else {
                    pp = &(*pp)->next_free;
                }
            }
            std::shared_ptr<ExecutableSlab>* sp_ptr = &p.slab_head;
            while (*sp_ptr) {
                if (sp_ptr->get() == slab) {
                    retired_slab = std::move(*sp_ptr);
                    *sp_ptr = std::move(retired_slab->pool_next);
                    --p.active_slabs;
                    break;
                }
                sp_ptr = &(*sp_ptr)->pool_next;
            }
        }
    }
    // `retired_slab` drops outside `p.mu` (caller's `ExecutableCode::slab_` also drops right after).
}

} // namespace detail

ExecutablePoolStats executable_pool_stats() noexcept {
    auto& p = pool_state();
    std::lock_guard<std::mutex> lk(p.mu);
    if (p.pool_pid != 0 && p.pool_pid != ::getpid()) {
        return ExecutablePoolStats{};
    }
    return ExecutablePoolStats{
        K_CODE_SUBPAGE_BYTES,
        p.active_slabs,
        p.free_subpage_count,
        p.recycled_subpages,
        p.total_live_allocs,
    };
}

void install_jit_crash_handler() noexcept {
    if (g_crash_installed.exchange(true)) return;
    struct sigaction sa{};
    sa.sa_sigaction = &jit_crash_sigaction;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
    ::sigaction(SIGSEGV, &sa, nullptr);
    ::sigaction(SIGBUS, &sa, nullptr);
    ::sigaction(SIGILL, &sa, nullptr);
}

std::string symbolize_jit_pc(uintptr_t pc) {
    std::lock_guard<std::mutex> lk(g_sym_mu);
    const size_t n = std::min<size_t>(g_sym_count.load(std::memory_order_acquire), K_MAX_CRASH_SYMS);
    for (size_t i = n; i-- > 0;) {
        const auto& e = g_sym_ring[i];
        if (pc >= e.start_pc && pc < e.end_pc) {
            std::ostringstream oss;
            const uint32_t off = uint32_t(pc - e.start_pc);
            oss << e.name << "+0x" << std::hex << off << std::dec;
            for (const auto& d : e.disasm) {
                if (d.code_offset == off) oss << " [L" << d.py_line << ": " << d.mnemonic << "]";
            }
            return oss.str();
        }
    }
    return "external_or_unknown";
}

ExecutableCode materialize(std::span<const CodeEntrySpec> entries) noexcept {
    try {
        BundleLayout layout;
        if (!validate_and_plan_bundle(entries, layout)) return {};
        if (v16_debug_enabled()) [[unlikely]] {
            install_jit_crash_handler();
        }

        std::shared_ptr<ExecutableSlab> slab;
        uint32_t subpage_idx = K_INVALID_SUBPAGE;
        uint8_t* rx_dst = nullptr;

#if defined(__APPLE__) || defined(__linux__)
        ensure_fork_guards();
        const pid_t cur_pid = ::getpid();
        size_t off_in_slab = 0;

        struct SubpageLease {
            std::shared_ptr<ExecutableSlab>* slab = nullptr;
            uint32_t subpage_idx = K_INVALID_SUBPAGE;
            ~SubpageLease() noexcept {
                if (slab && *slab && subpage_idx != K_INVALID_SUBPAGE) {
                    detail::free_subpage(slab->get(), subpage_idx);
                }
            }
            void disarm() noexcept { slab = nullptr; subpage_idx = K_INVALID_SUBPAGE; }
        } lease;

        size_t reserve_bytes = layout.total_bytes;
#if defined(__APPLE__) && !defined(__aarch64__)
        // On macOS x86_64, align each sub-page allocation to OS page granularity (4 KiB) so
        // `mprotect(RW->RX)` touches only freshly reserved pages and NEVER strips EXEC from
        // concurrently executing sibling code in the same 64 KiB sub-page.
        const size_t x64_pg = host_page_size();
        reserve_bytes = (reserve_bytes + x64_pg - 1u) & ~(x64_pg - 1u);
#endif

        if (reserve_bytes <= K_CODE_SUBPAGE_BYTES &&
            reserve_subpage_slot(reserve_bytes, cur_pid, slab, subpage_idx, off_in_slab)) {
            lease.slab = &slab;
            lease.subpage_idx = subpage_idx;
            rx_dst = slab->rx_base + off_in_slab;
#if defined(__APPLE__) && defined(__aarch64__)
            {
                JitWriteGuard write_guard;
                write_and_relocate_bundle(rx_dst, entries, layout);
            }
            ::sys_icache_invalidate(rx_dst, layout.total_bytes);
#elif defined(__APPLE__)
            {
                std::lock_guard<std::mutex> rw_lk(slab->rw_mu);
                if (::mprotect(rx_dst, reserve_bytes, PROT_READ | PROT_WRITE) != 0) {
                    return {};
                }
                write_and_relocate_bundle(rx_dst, entries, layout);
                __builtin___clear_cache(reinterpret_cast<char*>(rx_dst),
                                        reinterpret_cast<char*>(rx_dst) + layout.total_bytes);
                if (::mprotect(rx_dst, reserve_bytes, PROT_READ | PROT_EXEC) != 0) {
                    (void)::mprotect(rx_dst, reserve_bytes, PROT_NONE);
                    return {};
                }
            }
#elif defined(__linux__)
            {
                // Stage relocated bundle in thread-local memory (zero heap alloc for <= 4 KiB)
                // and publish into the RX-only `memfd` via `pwrite` (zero writable VMA, zero `mprotect`).
                constexpr size_t K_STACK_STAGE_BYTES = 4096u;
                alignas(64) uint8_t stack_stage[K_STACK_STAGE_BYTES];
                std::unique_ptr<uint8_t[]> heap_stage;
                uint8_t* stage_ptr = stack_stage;
                if (layout.total_bytes > K_STACK_STAGE_BYTES) {
                    heap_stage.reset(new (std::nothrow) uint8_t[layout.total_bytes]);
                    if (!heap_stage) return {};
                    stage_ptr = heap_stage.get();
                }
                std::memset(stage_ptr, 0, layout.total_bytes);
                write_and_relocate_bundle(stage_ptr, entries, layout);
                size_t written = 0;
                while (written < layout.total_bytes) {
                    const ssize_t n = ::pwrite(slab->memfd, stage_ptr + written,
                                               layout.total_bytes - written,
                                               static_cast<off_t>(off_in_slab + written));
                    if (n > 0) {
                        written += static_cast<size_t>(n);
                    } else if (n < 0 && errno == EINTR) {
                        continue;
                    } else {
                        return {};
                    }
                }
            }
            __builtin___clear_cache(reinterpret_cast<char*>(rx_dst),
                                    reinterpret_cast<char*>(rx_dst) + layout.total_bytes);
#endif
        } else {
            // Oversized bundle (> 64 KiB) or memfd-unavailable fallback: dedicated single-use mapping.
            const size_t pg = host_page_size();
            const size_t cap = (layout.total_bytes + pg - 1u) & ~(pg - 1u);
#if defined(__APPLE__) && defined(__aarch64__)
            void* mem = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE | PROT_EXEC,
                               MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
            if (mem == MAP_FAILED) return {};
            auto isolated = std::make_shared<ExecutableSlab>();
            isolated->rx_base = static_cast<uint8_t*>(mem);
            isolated->cap = cap;
            isolated->owner_pid = cur_pid;
            {
                JitWriteGuard write_guard;
                write_and_relocate_bundle(isolated->rx_base, entries, layout);
            }
            ::sys_icache_invalidate(isolated->rx_base, layout.total_bytes);
            slab = std::move(isolated);
            rx_dst = slab->rx_base;
#else
            void* mem = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mem == MAP_FAILED) return {};
            auto isolated = std::make_shared<ExecutableSlab>();
            isolated->rx_base = static_cast<uint8_t*>(mem);
            isolated->cap = cap;
            isolated->owner_pid = cur_pid;
            write_and_relocate_bundle(isolated->rx_base, entries, layout);
            if (::mprotect(mem, cap, PROT_READ | PROT_EXEC) != 0) return {};
            __builtin___clear_cache(reinterpret_cast<char*>(mem),
                                    reinterpret_cast<char*>(mem) + layout.total_bytes);
            slab = std::move(isolated);
            rx_dst = slab->rx_base;
#endif
        }
#else
        const size_t pg = host_page_size();
        const size_t cap = (layout.total_bytes + pg - 1u) & ~(pg - 1u);
        void* mem = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return {};
        auto isolated = std::make_shared<ExecutableSlab>();
        isolated->rx_base = static_cast<uint8_t*>(mem);
        isolated->cap = cap;
        write_and_relocate_bundle(isolated->rx_base, entries, layout);
        if (::mprotect(mem, cap, PROT_READ | PROT_EXEC) != 0) return {};
        __builtin___clear_cache(reinterpret_cast<char*>(mem),
                                reinterpret_cast<char*>(mem) + layout.total_bytes);
        slab = std::move(isolated);
        rx_dst = slab->rx_base;
#endif

        register_symbols(rx_dst, entries, layout);
        void* entry_ptrs[K_MAX_BUNDLE_ENTRIES]{};
        for (size_t i = 0; i < entries.size(); ++i) entry_ptrs[i] = rx_dst + layout.entry_off[i];
#if defined(__APPLE__) || defined(__linux__)
        lease.disarm();
#endif
        return ExecutableCode(std::move(slab), subpage_idx, layout.total_code_bytes,
                              std::span<void* const>(entry_ptrs, entries.size()));
    } catch (...) {
        return {};
    }
}

} // namespace v16::substrate
