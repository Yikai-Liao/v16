#pragma once

#include "substrate/mach_ir.hpp"

#include <cstddef>
#include <string_view>

namespace fulmen::substrate {

class ExecutableCodeHandle {
public:
    ExecutableCodeHandle() = default;
    ExecutableCodeHandle(void* base, size_t total_bytes, void* entry_fn) noexcept
        : base_(base), total_bytes_(total_bytes), entry_fn_(entry_fn) {}
    ~ExecutableCodeHandle() { release(); }

    ExecutableCodeHandle(const ExecutableCodeHandle&) = delete;
    ExecutableCodeHandle& operator=(const ExecutableCodeHandle&) = delete;

    ExecutableCodeHandle(ExecutableCodeHandle&& o) noexcept
        : base_(o.base_), total_bytes_(o.total_bytes_), entry_fn_(o.entry_fn_) {
        o.base_ = nullptr; o.total_bytes_ = 0; o.entry_fn_ = nullptr;
    }
    ExecutableCodeHandle& operator=(ExecutableCodeHandle&& o) noexcept {
        if (this != &o) { release(); base_ = o.base_; total_bytes_ = o.total_bytes_; entry_fn_ = o.entry_fn_; o.base_ = nullptr; o.total_bytes_ = 0; o.entry_fn_ = nullptr; }
        return *this;
    }

    bool valid() const noexcept { return entry_fn_ != nullptr; }
    size_t code_bytes() const noexcept { return total_bytes_; }
    template <typename FnPtr> FnPtr entry_as() const noexcept { return reinterpret_cast<FnPtr>(entry_fn_); }
    void release() noexcept;

private:
    void* base_ = nullptr;
    size_t total_bytes_ = 0;
    void* entry_fn_ = nullptr;
};

ExecutableCodeHandle materialize_executable(const CompiledArtifact& artifact, std::string_view symbol_name);

} // namespace fulmen::substrate
