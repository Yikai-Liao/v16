#include "substrate/executable_pool.hpp"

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
#include <ucontext.h>
#endif

namespace fulmen::substrate {

struct ExecutableSlab {
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t used = 0;
    ~ExecutableSlab() { if (base && cap) ::munmap(base, cap); }
};

namespace {

struct JitSymEntry {
    uintptr_t start_pc = 0;
    uintptr_t end_pc = 0;
    char name[96]{};
    std::vector<AsmLineRecord> disasm;
};

constexpr size_t kMaxCrashSyms = 2048;
JitSymEntry g_sym_ring[kMaxCrashSyms];
std::atomic<size_t> g_sym_count{0};
std::atomic<bool> g_crash_installed{false};

#if defined(__APPLE__)
std::mutex g_slab_mu;
std::shared_ptr<ExecutableSlab> g_cur_slab;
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
                "  [%s] 0x%llx -> fulmen::%s + 0x%x (%u bytes)\n",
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
        "\n=== [FULMEN JIT CRASH DIAGNOSTIC] %s fault_addr=0x%llx pc=0x%llx lr=0x%llx sp=0x%llx fp=0x%llx ===\n",
        sname, (unsigned long long)fault_addr, (unsigned long long)pc,
        (unsigned long long)lr, (unsigned long long)sp, (unsigned long long)fp);
    if (n > 0) (void)::write(STDERR_FILENO, hdr, size_t(n));
    dump_pc_context(STDERR_FILENO, "PC", pc);
    dump_pc_context(STDERR_FILENO, "LR", lr);
#if defined(__APPLE__) && defined(__aarch64__)
    if (uctx_raw) {
        auto* uc = static_cast<ucontext_t*>(uctx_raw);
        for (int r = 0; r < 29; r += 4) {
            int rl = std::snprintf(hdr, sizeof(hdr), "  x%02d=%016llx x%02d=%016llx x%02d=%016llx x%02d=%016llx\n",
                r, (unsigned long long)uc->uc_mcontext->__ss.__x[r],
                r + 1, (unsigned long long)(r + 1 < 29 ? uc->uc_mcontext->__ss.__x[r + 1] : 0),
                r + 2, (unsigned long long)(r + 2 < 29 ? uc->uc_mcontext->__ss.__x[r + 2] : 0),
                r + 3, (unsigned long long)(r + 3 < 29 ? uc->uc_mcontext->__ss.__x[r + 3] : 0));
            if (rl > 0) (void)::write(STDERR_FILENO, hdr, size_t(rl));
        }
    }
#endif
    std::signal(sig, SIG_DFL);
    std::raise(sig);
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

ExecutableCodeHandle materialize_executable(const CompiledArtifact& art, std::string_view sym) {
    if (!art.ok() || art.arch != host_arch() || art.raw_buffer.empty()) return {};
    if (const char* dbg = std::getenv("FULMEN_DEBUG"); dbg && dbg[0] && dbg[0] != '0')
        install_jit_crash_handler();

    const size_t raw_sz = art.raw_buffer.size();
#if defined(__APPLE__)
    const size_t aligned_sz = (raw_sz + 63u) & ~size_t(63u);
    std::shared_ptr<ExecutableSlab> slab;
    uint8_t* dst = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_slab_mu);
        if (!g_cur_slab || g_cur_slab->used + aligned_sz > g_cur_slab->cap) {
            const size_t cap = std::max<size_t>(2ULL << 20, (aligned_sz + 16383u) & ~size_t(16383u));
            void* mem = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE | PROT_EXEC,
                               MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
            if (mem == MAP_FAILED) return {};
            g_cur_slab = std::make_shared<ExecutableSlab>();
            g_cur_slab->base = static_cast<uint8_t*>(mem);
            g_cur_slab->cap = cap;
        }
        slab = g_cur_slab;
        dst = slab->base + slab->used;
        slab->used += aligned_sz;
    }
#if defined(__aarch64__)
    ::pthread_jit_write_protect_np(0);
    std::memcpy(dst, art.raw_buffer.data(), raw_sz);
    ::pthread_jit_write_protect_np(1);
    void* entry = dst + art.entry_offset;
    ::sys_icache_invalidate(dst, raw_sz);
#else
    std::memcpy(dst, art.raw_buffer.data(), raw_sz);
    void* entry = dst + art.entry_offset;
    __builtin___clear_cache(reinterpret_cast<char*>(dst), reinterpret_cast<char*>(dst) + raw_sz);
#endif
#else
    const size_t pg = size_t(::sysconf(_SC_PAGESIZE));
    const size_t cap = (raw_sz + pg - 1u) & ~(pg - 1u);
    void* mem = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return {};
    std::memcpy(mem, art.raw_buffer.data(), raw_sz);
    if (::mprotect(mem, cap, PROT_READ | PROT_EXEC) != 0) { ::munmap(mem, cap); return {}; }
    auto slab = std::make_shared<ExecutableSlab>();
    slab->base = static_cast<uint8_t*>(mem);
    slab->cap = cap;
    slab->used = cap;
    void* entry = slab->base + art.entry_offset;
    __builtin___clear_cache(reinterpret_cast<char*>(mem), reinterpret_cast<char*>(mem) + raw_sz);
#endif

    const size_t idx = g_sym_count.fetch_add(1, std::memory_order_relaxed) % kMaxCrashSyms;
    auto& se = g_sym_ring[idx];
    se.start_pc = reinterpret_cast<uintptr_t>(entry);
    se.end_pc = se.start_pc + art.code_size();
    const size_t nlen = std::min<size_t>(sym.size(), sizeof(se.name) - 1);
    std::memcpy(se.name, sym.data(), nlen);
    se.name[nlen] = '\0';
    se.disasm = art.disasm;

    return ExecutableCodeHandle(std::move(slab), art.code_size(), entry);
}

} // namespace fulmen::substrate
