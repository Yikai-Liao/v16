#pragma once

// ============================================================================
// Co-Located W^X Executable Slab Pool
// ----------------------------------------------------------------------------
// Packs compiled functions at 64-byte alignment into shared 2 MiB W^X slabs to
// minimize I-TLB misses across JIT call graphs and eliminate per-fn mmap calls.
// ============================================================================

#include "substrate/mach_ir.hpp"

#include <cstddef>
#include <memory>
#include <string_view>

namespace fulmen::substrate {

struct ExecutableSlab;

class ExecutableCodeHandle {
public:
    ExecutableCodeHandle() = default;
    ExecutableCodeHandle(std::shared_ptr<ExecutableSlab> slab, size_t code_bytes, void* entry_fn) noexcept
        : slab_(std::move(slab)), code_bytes_(code_bytes), entry_fn_(entry_fn) {}

    bool valid() const noexcept { return entry_fn_ != nullptr; }
    size_t code_bytes() const noexcept { return code_bytes_; }
    template <typename FnPtr> FnPtr entry_as() const noexcept { return reinterpret_cast<FnPtr>(entry_fn_); }
    void release() noexcept { slab_.reset(); code_bytes_ = 0; entry_fn_ = nullptr; }

private:
    std::shared_ptr<ExecutableSlab> slab_;
    size_t code_bytes_ = 0;
    void* entry_fn_ = nullptr;
};

ExecutableCodeHandle materialize_executable(const CompiledArtifact& artifact, std::string_view symbol_name);
void install_jit_crash_handler() noexcept;
std::string symbolize_jit_pc(uintptr_t pc);

} // namespace fulmen::substrate
