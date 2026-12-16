// SPDX-License-Identifier: MIT
#pragma once

// Type-stable compiled_unit header pool, 2 MiB W^X code_slab subpage allocator
// (with offset-0 256 B spill trampoline and per-slab .eh_frame DWARF FDEs),
// quarantine_poison / profile_quarantine modes, and sym_arena registration hooks.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>

#include "substrate/abi.hpp"
#include "substrate/debug.hpp"
#include "substrate/mach_ir.hpp"

namespace v16::substrate {

inline constexpr int32_t  UNIT_FRAME_OFFSET     = 16;
inline constexpr uint32_t CODE_SLAB_BYTES       = 2u << 20;
inline constexpr uint32_t CODE_SUBPAGE_BYTES    = 64u << 10;
inline constexpr uint32_t SLAB_TRAMPOLINE_BYTES = 256u;
inline constexpr uint8_t  MAX_UNIT_ENTRIES      = kMaxBundleEntries;

enum class alloc_mode : uint8_t {
    normal            = 0,
    quarantine_poison = 1,
};

void set_alloc_mode(alloc_mode mode) noexcept;
[[nodiscard]] alloc_mode get_alloc_mode() noexcept;

void set_profile_quarantine(bool active) noexcept;
[[nodiscard]] bool profile_quarantine_active() noexcept;

using unit_reclaim_fn = void (*)(void* ctx) noexcept;

// Allocated from process-lifetime type-stable memory (never unmapped); only subpage_base recycles.
struct compiled_unit {
    std::atomic<uint32_t> pin_count{0};
    std::atomic<uint32_t> unit_epoch{0};
    uint32_t              expected_dep_epoch{0};
    std::atomic<uint8_t>  detached{0};
    uint8_t               subpage_count{1};
    uint16_t              slab_idx{0};
    uint8_t*              subpage_base{nullptr};
    uint32_t              sym_record_id{0};
    prim::compile_metrics metrics{};
    void*                 entry_ptrs[MAX_UNIT_ENTRIES]{};
    uint32_t              code_bytes{0};
    uint8_t               entry_count{0};
    uint8_t               pad_u8[3]{};
    void*                 reclaim_ctx{nullptr};
    unit_reclaim_fn       on_reclaim{nullptr};
};

void release_unit_pin(compiled_unit* u) noexcept;

// Lock-free pin protocol over type-stable headers (zero UAF across concurrent retirement).
[[nodiscard]] inline compiled_unit* try_pin_unit(
    const std::atomic<compiled_unit*>& slot) noexcept {
    compiled_unit* u = slot.load(std::memory_order_acquire);
    while (u != nullptr) {
        if (u->detached.load(std::memory_order_acquire) != 0u) {
            compiled_unit* next = slot.load(std::memory_order_acquire);
            if (next == u) return nullptr;
            u = next;
            continue;
        }
        const uint32_t epoch = u->unit_epoch.load(std::memory_order_acquire);
        uint32_t count = u->pin_count.load(std::memory_order_relaxed);
        while (count != 0u) {
            if (u->pin_count.compare_exchange_weak(
                    count, count + 1u,
                    std::memory_order_acquire, std::memory_order_relaxed)) {
                if (slot.load(std::memory_order_acquire) == u &&
                    u->unit_epoch.load(std::memory_order_acquire) == epoch &&
                    u->detached.load(std::memory_order_acquire) == 0u) {
                    return u;
                }
                release_unit_pin(u);
                break;
            }
        }
        compiled_unit* next = slot.load(std::memory_order_acquire);
        if (next == u) return nullptr;
        u = next;
    }
    return nullptr;
}

struct sym_reg_desc {
    uint64_t                        start_pc{0};
    uint64_t                        end_pc{0};
    std::string_view                qualname{};
    std::string_view                filename{};
    std::span<const prim::pc_loc>   pc_locs{};
    std::span<const prim::prim_loc> prim_locs{};
    uint32_t                        epilogue_offset{0};
    uint16_t                        prologue_bytes{0};
    uint16_t                        epilogue_bytes{0};
};

[[nodiscard]] uint64_t clock_monotonic_ns() noexcept;
void warm_sym_arena() noexcept;
[[nodiscard]] uint32_t register_sym_record(const sym_reg_desc& desc) noexcept;
void mark_sym_unloaded(uint32_t sym_record_id) noexcept;

struct code_entry_spec {
    const CompiledArtifact*         artifact{nullptr};
    std::string_view                symbol_name{};
    const InspectArtifact*          inspect{nullptr};
    std::string_view                filename{};
    std::span<const prim::pc_loc>   pc_locs{};
    std::span<const prim::prim_loc> prim_locs{};
    uint32_t                        epilogue_offset{0};
    uint16_t                        prologue_bytes{0};
    uint16_t                        epilogue_bytes{0};
};

struct code_pool_stats {
    size_t   subpage_bytes{CODE_SUBPAGE_BYTES};
    size_t   active_slabs{0};
    size_t   recycled_subpages{0};
    size_t   quarantined_subpages{0};
    uint64_t unit_allocs{0};
    uint64_t unit_reclaims{0};
    uint64_t live_units{0};
};

[[nodiscard]] compiled_unit* acquire_compiled_unit(
    std::span<const code_entry_spec> entries) noexcept;
[[nodiscard]] uint8_t* slab_trampoline_pc(const compiled_unit* u) noexcept;
[[nodiscard]] bool install_slab_trampoline(
    uint16_t slab_idx, std::span<const uint8_t> code) noexcept;
[[nodiscard]] size_t build_deopt_slab_trampoline(
    TargetArch arch, std::span<uint8_t, SLAB_TRAMPOLINE_BYTES> out_buf) noexcept;
[[nodiscard]] code_pool_stats get_code_pool_stats() noexcept;

} // namespace v16::substrate
