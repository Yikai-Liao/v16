// SPDX-License-Identifier: MIT
#include "substrate/executable_pool.hpp"

#include <algorithm>
#include <atomic>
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

struct ExecutableSlab {
    uint8_t* rx_base = nullptr;
    uint8_t* rw_base = nullptr;
    size_t cap = 0;
    size_t used = 0;
    pid_t owner_pid = 0;
    bool dual_mapped = false;

    ~ExecutableSlab() {
        if (rx_base && cap) ::munmap(rx_base, cap);
        if (dual_mapped && rw_base && rw_base != rx_base && cap) ::munmap(rw_base, cap);
    }
};

namespace {

struct JitSymEntry {
    uintptr_t start_pc = 0;
    uintptr_t end_pc = 0;
    char name[96]{};
    std::vector<AsmLineRecord> disasm;
};

constexpr size_t kMaxCrashSyms = 2048;
constexpr size_t kSlabBytes = 2ULL << 20;
constexpr size_t kMaxBundleEntries = 255;

JitSymEntry g_sym_ring[kMaxCrashSyms];
std::atomic<size_t> g_sym_count{0};
std::mutex g_sym_mu;
std::atomic<bool> g_crash_installed{false};

std::mutex g_slab_mu;
std::shared_ptr<ExecutableSlab> g_cur_slab;

bool v16_debug_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* dbg = std::getenv("V16_DEBUG");
        return dbg && dbg[0] && dbg[0] != '0';
    }();
    return enabled;
}

#if defined(__APPLE__) || defined(__linux__)
void ensure_fork_guards() noexcept {
    static std::once_flag once;
    std::call_once(once, []() {
        ::pthread_atfork(
            +[]() { g_slab_mu.lock(); },
            +[]() { g_slab_mu.unlock(); },
            +[]() { g_slab_mu.unlock(); });
    });
}
#endif

size_t host_page_size() noexcept {
    static const size_t pg = []() noexcept {
        const long p = ::sysconf(_SC_PAGESIZE);
        return p > 0 ? static_cast<size_t>(p) : 4096u;
    }();
    return pg;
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
    const size_t n = std::min<size_t>(g_sym_count.load(std::memory_order_acquire), kMaxCrashSyms);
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
    uintptr_t fault_addr = info ? reinterpret_cast<uintptr_t>(info->si_addr) : 0;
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
    int n = std::snprintf(hdr, sizeof(hdr),
        "\n=== [V16 JIT CRASH DIAGNOSTIC] %s fault_addr=0x%llx pc=0x%llx lr=0x%llx sp=0x%llx fp=0x%llx ===\n",
        sname, (unsigned long long)fault_addr, (unsigned long long)pc,
        (unsigned long long)lr, (unsigned long long)sp, (unsigned long long)fp);
    if (n > 0) (void)::write(STDERR_FILENO, hdr, size_t(n));
    dump_pc_context(STDERR_FILENO, "PC", pc);
    dump_pc_context(STDERR_FILENO, "LR", lr);
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

#if defined(__linux__)
std::shared_ptr<ExecutableSlab> allocate_linux_dual_slab(size_t min_bytes, pid_t pid) noexcept {
    const size_t pg = host_page_size();
    const size_t cap = std::max<size_t>(kSlabBytes, (min_bytes + pg - 1u) & ~(pg - 1u));
#if defined(SYS_memfd_create)
    const int fd = static_cast<int>(::syscall(SYS_memfd_create, "v16_jit_slab", MFD_CLOEXEC));
    if (fd >= 0) {
        if (::ftruncate(fd, static_cast<off_t>(cap)) == 0) {
            void* rw = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            void* rx = (rw != MAP_FAILED)
                ? ::mmap(nullptr, cap, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0)
                : MAP_FAILED;
            ::close(fd);
            if (rw != MAP_FAILED && rx != MAP_FAILED) {
                auto slab = std::make_shared<ExecutableSlab>();
                slab->rw_base = static_cast<uint8_t*>(rw);
                slab->rx_base = static_cast<uint8_t*>(rx);
                slab->cap = cap;
                slab->owner_pid = pid;
                slab->dual_mapped = true;
                return slab;
            }
            if (rw != MAP_FAILED) ::munmap(rw, cap);
            if (rx != MAP_FAILED) ::munmap(rx, cap);
            return nullptr;
        }
        ::close(fd);
    }
#endif
    (void)pid;
    return nullptr;
}
#endif

struct BundleLayout {
    size_t total_bytes = 0;
    size_t total_code_bytes = 0;
    size_t buf_off[kMaxBundleEntries]{};
    size_t entry_off[kMaxBundleEntries]{};
};

bool validate_and_plan_bundle(std::span<const CodeEntrySpec> entries, BundleLayout& out) noexcept {
    if (entries.empty() || entries.size() > kMaxBundleEntries) return false;
    const TargetArch host = host_arch();

    size_t cur = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const CompiledArtifact* art = entries[i].artifact;
        if (!art || !art->ok() || art->arch != host || art->raw_buffer.empty()) return false;
        if (art->entry_offset > art->raw_buffer.size()) return false;
        // Align each entry point (buf_off + entry_offset) to 64 bytes for I-cache fetch alignment.
        const size_t pad = (64u - ((cur + art->entry_offset) & 63u)) & 63u;
        out.buf_off[i] = cur + pad;
        out.entry_off[i] = out.buf_off[i] + art->entry_offset;
        cur = out.buf_off[i] + art->raw_buffer.size();
        out.total_code_bytes += art->code_size();
    }
    out.total_bytes = (cur + 63u) & ~size_t(63u);

    // Validate all intra-bundle relocations and displacement bounds BEFORE writing any bytes.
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
        const size_t idx = g_sym_count.load(std::memory_order_relaxed) % kMaxCrashSyms;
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

} // namespace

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
    const size_t n = std::min<size_t>(g_sym_count.load(std::memory_order_acquire), kMaxCrashSyms);
    for (size_t i = n; i-- > 0;) {
        const auto& e = g_sym_ring[i];
        if (pc >= e.start_pc && pc < e.end_pc) {
            std::ostringstream oss;
            uint32_t off = uint32_t(pc - e.start_pc);
            oss << e.name << "+0x" << std::hex << off << std::dec;
            for (const auto& d : e.disasm)
                if (d.code_offset == off) oss << " [L" << d.py_line << ": " << d.mnemonic << "]";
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
        uint8_t* rw_dst = nullptr;
        uint8_t* rx_dst = nullptr;

#if defined(__APPLE__)
        ensure_fork_guards();
        {
            const pid_t cur_pid = ::getpid();
            std::lock_guard<std::mutex> lk(g_slab_mu);
            if (g_cur_slab && g_cur_slab->owner_pid != cur_pid) g_cur_slab.reset();
            if (!g_cur_slab || g_cur_slab->used + layout.total_bytes > g_cur_slab->cap) {
                const size_t pg = host_page_size();
                const size_t cap = std::max<size_t>(kSlabBytes, (layout.total_bytes + pg - 1u) & ~(pg - 1u));
                void* mem = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE | PROT_EXEC,
                                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
                if (mem == MAP_FAILED) return {};
                g_cur_slab = std::make_shared<ExecutableSlab>();
                g_cur_slab->rx_base = static_cast<uint8_t*>(mem);
                g_cur_slab->rw_base = g_cur_slab->rx_base;
                g_cur_slab->cap = cap;
                g_cur_slab->owner_pid = cur_pid;
            }
            slab = g_cur_slab;
            rw_dst = slab->rw_base + slab->used;
            rx_dst = slab->rx_base + slab->used;
            slab->used += layout.total_bytes;
        }
#if defined(__aarch64__)
        {
            JitWriteGuard write_guard;
            write_and_relocate_bundle(rw_dst, entries, layout);
        }
        ::sys_icache_invalidate(rx_dst, layout.total_bytes);
#else
        write_and_relocate_bundle(rw_dst, entries, layout);
        __builtin___clear_cache(reinterpret_cast<char*>(rx_dst),
                                reinterpret_cast<char*>(rx_dst) + layout.total_bytes);
#endif
#elif defined(__linux__)
        ensure_fork_guards();
        bool used_dual = false;
        {
            const pid_t cur_pid = ::getpid();
            std::lock_guard<std::mutex> lk(g_slab_mu);
            if (g_cur_slab && g_cur_slab->owner_pid != cur_pid) g_cur_slab.reset();
            if (g_cur_slab && g_cur_slab->dual_mapped &&
                g_cur_slab->used + layout.total_bytes <= g_cur_slab->cap) {
                slab = g_cur_slab;
                rw_dst = slab->rw_base + slab->used;
                rx_dst = slab->rx_base + slab->used;
                slab->used += layout.total_bytes;
                used_dual = true;
            } else {
                auto fresh = allocate_linux_dual_slab(layout.total_bytes, cur_pid);
                if (fresh) {
                    g_cur_slab = std::move(fresh);
                    slab = g_cur_slab;
                    rw_dst = slab->rw_base;
                    rx_dst = slab->rx_base;
                    slab->used = layout.total_bytes;
                    used_dual = true;
                }
            }
        }
        if (used_dual) {
            // Permanent RW alias write + dual-address icache sync: zero mprotect on live code!
            write_and_relocate_bundle(rw_dst, entries, layout);
            __builtin___clear_cache(reinterpret_cast<char*>(rw_dst),
                                    reinterpret_cast<char*>(rw_dst) + layout.total_bytes);
            __builtin___clear_cache(reinterpret_cast<char*>(rx_dst),
                                    reinterpret_cast<char*>(rx_dst) + layout.total_bytes);
        } else {
            // Isolated single-use page-seal fallback when memfd_create is unavailable.
            const size_t pg = host_page_size();
            const size_t cap = (layout.total_bytes + pg - 1u) & ~(pg - 1u);
            void* mem = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mem == MAP_FAILED) return {};
            auto isolated = std::make_shared<ExecutableSlab>();
            isolated->rx_base = static_cast<uint8_t*>(mem);
            isolated->rw_base = isolated->rx_base;
            isolated->cap = cap;
            isolated->used = cap;
            write_and_relocate_bundle(isolated->rw_base, entries, layout);
            if (::mprotect(mem, cap, PROT_READ | PROT_EXEC) != 0) return {};
            __builtin___clear_cache(reinterpret_cast<char*>(mem),
                                    reinterpret_cast<char*>(mem) + layout.total_bytes);
            slab = std::move(isolated);
            rx_dst = slab->rx_base;
        }
#else
        const size_t pg = host_page_size();
        const size_t cap = (layout.total_bytes + pg - 1u) & ~(pg - 1u);
        void* mem = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return {};
        auto isolated = std::make_shared<ExecutableSlab>();
        isolated->rx_base = static_cast<uint8_t*>(mem);
        isolated->rw_base = isolated->rx_base;
        isolated->cap = cap;
        isolated->used = cap;
        write_and_relocate_bundle(isolated->rw_base, entries, layout);
        if (::mprotect(mem, cap, PROT_READ | PROT_EXEC) != 0) return {};
        __builtin___clear_cache(reinterpret_cast<char*>(mem),
                                reinterpret_cast<char*>(mem) + layout.total_bytes);
        slab = std::move(isolated);
        rx_dst = slab->rx_base;
#endif

        register_symbols(rx_dst, entries, layout);
        void* entry_ptrs[kMaxBundleEntries]{};
        for (size_t i = 0; i < entries.size(); ++i) entry_ptrs[i] = rx_dst + layout.entry_off[i];
        return ExecutableCode(std::move(slab), layout.total_code_bytes,
                              std::span<void* const>(entry_ptrs, entries.size()));
    } catch (...) {
        return {};
    }
}

} // namespace v16::substrate
