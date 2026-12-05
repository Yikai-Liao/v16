#include "substrate/executable_pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

namespace fulmen::substrate {

struct ExecutableSlab {
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t used = 0;
    ~ExecutableSlab() { if (base && cap) ::munmap(base, cap); }
};

namespace {
#if defined(__APPLE__) && defined(__aarch64__)
std::mutex g_slab_mu;
std::shared_ptr<ExecutableSlab> g_cur_slab;
#endif
} // namespace

ExecutableCodeHandle materialize_executable(const CompiledArtifact& art, std::string_view sym) {
    if (!art.ok() || art.arch != host_arch() || art.raw_buffer.empty()) return {};
    const size_t raw_sz = art.raw_buffer.size();

#if defined(__APPLE__) && defined(__aarch64__)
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
    ::pthread_jit_write_protect_np(0);
    std::memcpy(dst, art.raw_buffer.data(), raw_sz);
    ::pthread_jit_write_protect_np(1);
    void* entry = dst + art.entry_offset;
    ::sys_icache_invalidate(entry, art.code_size());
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
    __builtin___clear_cache(reinterpret_cast<char*>(entry), reinterpret_cast<char*>(entry) + art.code_size());
#endif

    if (const char* env = std::getenv("FULMEN_PERF"); env && env[0] && env[0] != '0') {
        char path[96];
        std::snprintf(path, sizeof(path), "/tmp/perf-%d.map", int(::getpid()));
        if (FILE* f = std::fopen(path, "a")) {
            std::fprintf(f, "%llx %zx fulmen::%.*s\n",
                         static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(entry)),
                         art.code_size(), int(sym.size()), sym.data());
            std::fclose(f);
        }
    }
    return ExecutableCodeHandle(std::move(slab), art.code_size(), entry);
}

} // namespace fulmen::substrate
