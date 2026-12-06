#pragma once

// ============================================================================
// Co-Located W^X Executable Slab Pool (`ExecutableCode` Unified Handle)
// ----------------------------------------------------------------------------
// Hides 2 MiB W^X slabs (macOS ARM64 per-thread `MAP_JIT` + RAII write guard;
// Linux `memfd_create` permanent RW/RX dual-mapping with page-seal fallback),
// instruction-cache invalidation, 64-byte entry alignment, and intra-bundle
// PC-relative relocations behind one RAII handle and one `materialize` API.
// ============================================================================

#include "substrate/mach_ir.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace v16::substrate {

struct ExecutableSlab;

struct CodeEntrySpec {
    const CompiledArtifact* artifact = nullptr;
    std::string_view symbol_name;
};

class ExecutableCode {
public:
    ExecutableCode() = default;
    ExecutableCode(std::shared_ptr<ExecutableSlab> slab, size_t code_bytes,
                   void* primary_entry, std::vector<void*> extra_entries = {}) noexcept
        : slab_(std::move(slab)),
          code_bytes_(code_bytes),
          primary_entry_(primary_entry),
          extra_entries_(std::move(extra_entries)) {}

    [[nodiscard]] bool valid() const noexcept { return primary_entry_ != nullptr; }
    [[nodiscard]] size_t code_bytes() const noexcept { return code_bytes_; }
    [[nodiscard]] uint8_t entry_count() const noexcept {
        return primary_entry_ ? static_cast<uint8_t>(1u + extra_entries_.size()) : 0u;
    }

    template <typename FnPtr>
    [[nodiscard]] FnPtr entry_as(uint8_t idx = 0) const noexcept {
        if (idx == 0) return reinterpret_cast<FnPtr>(primary_entry_);
        const size_t extra_idx = static_cast<size_t>(idx) - 1u;
        if (extra_idx < extra_entries_.size()) {
            return reinterpret_cast<FnPtr>(extra_entries_[extra_idx]);
        }
        return static_cast<FnPtr>(nullptr);
    }

    void release() noexcept {
        slab_.reset();
        code_bytes_ = 0;
        primary_entry_ = nullptr;
        extra_entries_.clear();
    }

private:
    std::shared_ptr<ExecutableSlab> slab_;
    size_t code_bytes_ = 0;
    void* primary_entry_ = nullptr;
    std::vector<void*> extra_entries_;
};

/**
 * Materialize one or more co-located entries into executable W^X memory and
 * resolve all intra-bundle PC-relative relocations atomically before publishing.
 *
 * Returns an invalid `ExecutableCode` (`!valid()`) on empty input, compile
 * error, architecture mismatch, out-of-bounds `target_idx`, or allocation failure.
 */
[[nodiscard]] ExecutableCode materialize(std::span<const CodeEntrySpec> entries) noexcept;

void install_jit_crash_handler() noexcept;
std::string symbolize_jit_pc(uintptr_t pc);

} // namespace v16::substrate
