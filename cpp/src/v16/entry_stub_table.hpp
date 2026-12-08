// SPDX-License-Identifier: MIT
#pragma once

/**
 * Partitioned 64 KiB immortal `EntryStubTable` eliminating Pre-entry and Post-leave
 * reclamation windows without `_PyEval_StopTheWorld`.
 *
 * Hides:
 *   - 64 KiB immortal RX pages (`512 B` shared page header + `1,016 x 64 B` monomorphic
 *     per-function stubs), allocated with standard `MAP_JIT` on macOS or `memfd_create`
 *     dual-mapping on Linux (zero `MAP_FIXED`);
 *   - Separate 64-byte-aligned RW `EntrySlotData` arrays holding a single atomic
 *     `std::atomic<CompiledPyUnit*> active_unit` pointer (acquire/release, zero torn reads);
 *   - Lock-free slot pointer lookup, atomic unit binding/retirement, and EBR-deferred slot
 *     recycling.
 *
 * Caller contract:
 *   Allocate slots via `alloc_slot()`, bind/unbind units via `store_slot()`, and return
 *   destroyed function slots via `recycle_slot()` ONLY after EBR confirms the slot's
 *   retirement epoch is no longer observable by any reader.
 *
 * Failure semantics:
 *   `alloc_slot()` returns `ENTRY_STUB_INVALID` if OS virtual memory or table capacity is
 *   exhausted; callers cleanly fall back to `orig_vectorcall`.
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "substrate/arch_traits.hpp"

namespace v16 {

struct CompiledPyUnit;
struct EbrGlobalState;
struct FastTlsSlot;
struct ThreadStatsShard;

inline constexpr size_t STUB_PAGE_BYTES = 65536u;
inline constexpr size_t STUB_HEADER_BYTES = 512u;
inline constexpr size_t STUB_SLOT_BYTES = 64u;
inline constexpr size_t STUB_SLOTS_PER_PAGE =
    (STUB_PAGE_BYTES - STUB_HEADER_BYTES) / STUB_SLOT_BYTES;
inline constexpr uint32_t ENTRY_STUB_INVALID = UINT32_MAX;

static_assert(STUB_SLOTS_PER_PAGE == 1016u, "64 KiB page with 512 B header must hold 1,016 x 64 B stubs");

struct EntrySlotData {
    std::atomic<CompiledPyUnit*> active_unit{nullptr};
};
static_assert(sizeof(EntrySlotData) == 8u, "EntrySlotData must be 8 bytes");
static_assert((STUB_SLOTS_PER_PAGE * sizeof(EntrySlotData)) % 64u == 0u,
              "RW slot array byte size must be a multiple of 64");

struct alignas(64) EntryStubPageHeader {
    EntrySlotData* slots_base = nullptr;            // +0
    void* fn_enter = nullptr;                       // +8
    void* fn_leave_ok = nullptr;                    // +16
    void* fn_slow_return = nullptr;                 // +24
    const FastTlsSlot* fast_tls_table = nullptr;    // +32
    const EbrGlobalState* ebr_state = nullptr;      // +40
    uint64_t magic = 0x5631365354554231ULL;         // +48
    uint64_t reserved_ = 0;                         // +56
};
static_assert(sizeof(EntryStubPageHeader) == 64u, "EntryStubPageHeader must be 64 bytes");

struct EntryStubOffsets {
    int32_t expected_nargs_off = 4;
    int32_t fast_calls_gil_off = 8;
    int32_t compiled_code_off = 0;
    int32_t compiled_globals_off = 0;
    int32_t compiled_builtins_off = 0;
    int32_t self_native_fn_off = 0;
    int32_t pyfunc_code_off = 0;
    int32_t pyfunc_globals_off = 0;
    int32_t pyfunc_builtins_off = 0;
    int32_t shard_native_calls_off = 0;
    int32_t shard_active_epoch_off = 24;
    int32_t shard_ft_jit_depth_off = 36;
    uint8_t tid_mode = 0;
};

[[nodiscard]] EntryStubOffsets host_entry_stub_offsets() noexcept;

/**
 * Emit a complete 64 KiB partitioned `EntryStubPage` image into `dst` for `arch`.
 * Exposed for cross-ISA dry verification and disassembly tests.
 */
[[nodiscard]] bool emit_entry_stub_page(
    v16::substrate::TargetArch arch, uint8_t* dst, const EntryStubPageHeader& hdr,
    const EntryStubOffsets& offs) noexcept;

class EntryStubTable {
public:
    static EntryStubTable& instance() noexcept;

    [[nodiscard]] uint32_t alloc_slot() noexcept;
    void recycle_slot(uint32_t slot_id) noexcept;

    [[nodiscard]] vectorcallfunc stub_fn(uint32_t slot_id) const noexcept;
    void store_slot(uint32_t slot_id, CompiledPyUnit* unit,
                    std::memory_order order = std::memory_order_release) noexcept;
    [[nodiscard]] CompiledPyUnit* load_slot(uint32_t slot_id) const noexcept;
    [[nodiscard]] bool is_stub_address(vectorcallfunc vc) const noexcept;

private:
    static constexpr size_t MAX_STUB_PAGES = 1024u;

    struct Page {
        uint8_t* rx_page = nullptr;
        EntrySlotData* rw_slots = nullptr;
    };
    struct SlotLoc {
        Page* page = nullptr;
        uint32_t local_idx = 0;
    };

    EntryStubTable() noexcept = default;
    ~EntryStubTable() = delete;
    EntryStubTable(const EntryStubTable&) = delete;
    EntryStubTable& operator=(const EntryStubTable&) = delete;

    [[nodiscard]] bool grow_page_locked() noexcept;
    [[nodiscard]] SlotLoc locate_slot(uint32_t slot_id) const noexcept;

    mutable std::mutex mu_;
    std::atomic<Page*> pages_[MAX_STUB_PAGES]{};
    std::atomic<uint32_t> page_count_{0};
    std::vector<uint32_t> free_slots_;
};

} // namespace v16

extern "C" {

struct V16StubEnterResult {
    void* unit_or_res;
    void* self_native_fn;
};

V16StubEnterResult v16_stub_enter(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames,
    v16::EntrySlotData* slot_ptr, v16::ThreadStatsShard** out_shard) noexcept;
void v16_stub_leave_ok(void* unit_raw, v16::ThreadStatsShard* shard) noexcept;
PyObject* v16_stub_slow_return(
    PyObject* callable, PyObject* const* args, void* unit_raw, int64_t bcode,
    v16::ThreadStatsShard* shard) noexcept;

} // extern "C"
