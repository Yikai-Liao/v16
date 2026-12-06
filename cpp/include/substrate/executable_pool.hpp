// SPDX-License-Identifier: MIT
#pragma once

// ============================================================================
// Co-Located W^X Executable Slab Pool (`ExecutableCode` Unified Handle)
// ----------------------------------------------------------------------------
// Hides 2 MiB W^X slabs (macOS ARM64 per-thread `MAP_JIT` + RAII write guard;
// Linux `memfd_create` permanent RW/RX dual-mapping with page-seal fallback),
// instruction-cache invalidation, 64-byte entry alignment, and intra-bundle
// PC-relative relocations behind one move-only RAII handle and one
// `materialize` API (zero heap allocations for bundles of <= 4 entries).
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>

#include "substrate/mach_ir.hpp"

namespace v16::substrate {

struct ExecutableSlab;

struct CodeEntrySpec {
    const CompiledArtifact* artifact = nullptr;
    std::string_view symbol_name;
    const InspectArtifact* inspect = nullptr;
};

class ExecutableCode {
public:
    static constexpr uint8_t kInlineEntries = 4;

    ExecutableCode() noexcept = default;
    ExecutableCode(std::shared_ptr<ExecutableSlab> slab, size_t code_bytes,
                   std::span<void* const> entries) noexcept
        : slab_(std::move(slab)), code_bytes_(code_bytes) {
        if (entries.empty() || entries.size() > 255u) {
            slab_.reset();
            code_bytes_ = 0;
            return;
        }
        const size_t n = entries.size();
        const size_t inline_n = (n < kInlineEntries) ? n : kInlineEntries;
        for (size_t i = 0; i < inline_n; ++i) entries_[i] = entries[i];
        if (n > kInlineEntries) {
            const size_t ext_n = n - kInlineEntries;
            extra_.reset(new (std::nothrow) void*[ext_n]);
            if (!extra_) {
                slab_.reset();
                code_bytes_ = 0;
                for (size_t i = 0; i < kInlineEntries; ++i) entries_[i] = nullptr;
                return;
            }
            for (size_t i = 0; i < ext_n; ++i) extra_[i] = entries[kInlineEntries + i];
        }
        entry_count_ = static_cast<uint8_t>(n);
    }

    ExecutableCode(const ExecutableCode&) = delete;
    ExecutableCode& operator=(const ExecutableCode&) = delete;

    ExecutableCode(ExecutableCode&& other) noexcept
        : slab_(std::move(other.slab_)),
          code_bytes_(other.code_bytes_),
          entry_count_(other.entry_count_),
          extra_(std::move(other.extra_)) {
        for (uint8_t i = 0; i < kInlineEntries; ++i) {
            entries_[i] = other.entries_[i];
            other.entries_[i] = nullptr;
        }
        other.code_bytes_ = 0;
        other.entry_count_ = 0;
    }

    ExecutableCode& operator=(ExecutableCode&& other) noexcept {
        if (this != &other) {
            slab_ = std::move(other.slab_);
            code_bytes_ = other.code_bytes_;
            entry_count_ = other.entry_count_;
            extra_ = std::move(other.extra_);
            for (uint8_t i = 0; i < kInlineEntries; ++i) {
                entries_[i] = other.entries_[i];
                other.entries_[i] = nullptr;
            }
            other.code_bytes_ = 0;
            other.entry_count_ = 0;
        }
        return *this;
    }

    ~ExecutableCode() = default;

    [[nodiscard]] bool valid() const noexcept { return entry_count_ > 0 && entries_[0] != nullptr; }
    [[nodiscard]] size_t code_bytes() const noexcept { return code_bytes_; }
    [[nodiscard]] uint8_t entry_count() const noexcept { return entry_count_; }

    template <typename FnPtr>
    [[nodiscard]] FnPtr entry_as(uint8_t idx = 0) const noexcept {
        if (idx >= entry_count_) return static_cast<FnPtr>(nullptr);
        void* p = (idx < kInlineEntries) ? entries_[idx] : (extra_ ? extra_[idx - kInlineEntries] : nullptr);
        return reinterpret_cast<FnPtr>(p);
    }

    void release() noexcept {
        slab_.reset();
        code_bytes_ = 0;
        entry_count_ = 0;
        for (uint8_t i = 0; i < kInlineEntries; ++i) entries_[i] = nullptr;
        extra_.reset();
    }

private:
    std::shared_ptr<ExecutableSlab> slab_;
    size_t code_bytes_ = 0;
    uint8_t entry_count_ = 0;
    void* entries_[kInlineEntries]{};
    std::unique_ptr<void*[]> extra_;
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
