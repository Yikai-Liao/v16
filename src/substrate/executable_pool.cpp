#include "substrate/executable_pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

namespace fulmen::substrate {

void ExecutableCodeHandle::release() noexcept {
    if (base_ && total_bytes_ > 0) ::munmap(base_, total_bytes_);
    base_ = nullptr; total_bytes_ = 0; entry_fn_ = nullptr;
}

ExecutableCodeHandle materialize_executable(const CompiledArtifact& art, std::string_view sym) {
    if (!art.ok() || art.arch != host_arch() || art.raw_buffer.empty()) return {};
    const size_t pg = size_t(::sysconf(_SC_PAGESIZE));
    const size_t raw_sz = art.raw_buffer.size();
    const size_t alloc_sz = (raw_sz + pg - 1) & ~(pg - 1);

#if defined(__APPLE__) && defined(__aarch64__)
    void* mem = ::mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem == MAP_FAILED) return {};
    ::pthread_jit_write_protect_np(0);
    std::memcpy(mem, art.raw_buffer.data(), raw_sz);
    ::pthread_jit_write_protect_np(1);
    void* entry = static_cast<uint8_t*>(mem) + art.entry_offset;
    ::sys_icache_invalidate(entry, art.code_size());
#else
    void* mem = ::mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return {};
    std::memcpy(mem, art.raw_buffer.data(), raw_sz);
    if (::mprotect(mem, alloc_sz, PROT_READ | PROT_EXEC) != 0) { ::munmap(mem, alloc_sz); return {}; }
    void* entry = static_cast<uint8_t*>(mem) + art.entry_offset;
    __builtin___clear_cache(reinterpret_cast<char*>(entry), reinterpret_cast<char*>(entry) + art.code_size());
#endif

    if (const char* env = std::getenv("FULMEN_PERF"); env && env[0] && env[0] != '0') {
        char path[96]; std::snprintf(path, sizeof(path), "/tmp/perf-%d.map", int(::getpid()));
        if (FILE* f = std::fopen(path, "a")) {
            std::fprintf(f, "%llx %zx fulmen::%.*s\n", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(entry)), art.code_size(), int(sym.size()), sym.data());
            std::fclose(f);
        }
    }
    return ExecutableCodeHandle(mem, alloc_sz, entry);
}

} // namespace fulmen::substrate
