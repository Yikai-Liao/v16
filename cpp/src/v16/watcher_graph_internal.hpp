// SPDX-License-Identifier: MIT
#pragma once

/**
 * Private internal state shared by `watcher_graph.cpp` (state machine, CPython watchers,
 * `stria`-backed registry, zero-STW EBR reclamation) and `jit_dispatch.cpp` (compilation,
 * single-flight `CompileLease`, `PendingCompileWatch`, warmup/invalidation trampolines,
 * bailout handling, and direct callee queries).
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#include <stria/flat_map.hpp>
#include <stria/flat_set.hpp>

#include "entry_stub_table.hpp"
#include "v16/watcher_graph.hpp"

namespace v16::detail {

[[nodiscard]] uint32_t& tls_compile_depth() noexcept;
[[nodiscard]] uint32_t& tls_watcher_depth() noexcept;

struct PendingCompileWatch;
[[nodiscard]] PendingCompileWatch*& tls_pending_compile_watch() noexcept;

struct CompileDepthGuard {
    CompileDepthGuard() noexcept { ++tls_compile_depth(); }
    ~CompileDepthGuard() noexcept { --tls_compile_depth(); }
    CompileDepthGuard(const CompileDepthGuard&) = delete;
    CompileDepthGuard& operator=(const CompileDepthGuard&) = delete;
};

struct WatcherCallbackGuard {
    WatcherCallbackGuard() noexcept { ++tls_watcher_depth(); }
    ~WatcherCallbackGuard() noexcept { --tls_watcher_depth(); }
    WatcherCallbackGuard(const WatcherCallbackGuard&) = delete;
    WatcherCallbackGuard& operator=(const WatcherCallbackGuard&) = delete;
};

/**
 * Chunked stable-address object pool returning direct `T*` pointers with O(1) reuse.
 */
template <typename T, size_t ChunkSize = 64u>
class SlabPool {
public:
    SlabPool() noexcept = default;
    ~SlabPool() noexcept = default; // Owned by immortal WatcherGraphImpl.
    SlabPool(const SlabPool&) = delete;
    SlabPool& operator=(const SlabPool&) = delete;

    template <typename... Args>
    [[nodiscard]] T* emplace(Args&&... args) {
        if (!free_head_) {
            grow_chunk();
        }
        Slot* slot = free_head_;
        free_head_ = slot->next;
        return new (slot->storage) T(std::forward<Args>(args)...);
    }

    void destroy(T* ptr) noexcept {
        if (!ptr) return;
        ptr->~T();
        auto* slot = reinterpret_cast<Slot*>(ptr);
        slot->next = free_head_;
        free_head_ = slot;
    }

private:
    union Slot {
        alignas(T) std::byte storage[sizeof(T)];
        Slot* next;
    };

    struct Chunk {
        Slot slots[ChunkSize];
    };

    void grow_chunk() {
        auto chunk = std::make_unique<Chunk>();
        for (size_t i = ChunkSize; i-- > 0;) {
            chunk->slots[i].next = free_head_;
            free_head_ = &chunk->slots[i];
        }
        chunks_.push_back(std::move(chunk));
    }

    std::vector<std::unique_ptr<Chunk>> chunks_;
    Slot* free_head_ = nullptr;
};

/**
 * Compact inline pointer set with lazy spill to `stria::flat_set<T*>`.
 */
template <typename T, size_t InlineN>
class InlinePtrSet {
public:
    InlinePtrSet() noexcept = default;

    bool insert(T* ptr) {
        if (!ptr) return false;
        if (overflow_) {
            return overflow_->insert(ptr).second;
        }
        for (uint8_t i = 0; i < inline_len_; ++i) {
            if (inline_[i] == ptr) return false;
        }
        if (inline_len_ < InlineN) {
            inline_[inline_len_++] = ptr;
            return true;
        }
        auto spilled = std::make_unique<stria::flat_set<T*>>(InlineN * 2u);
        for (uint8_t i = 0; i < inline_len_; ++i) {
            spilled->insert(inline_[i]);
        }
        const bool inserted = spilled->insert(ptr).second;
        overflow_ = std::move(spilled);
        inline_len_ = 0u;
        return inserted;
    }

    bool erase(T* ptr) noexcept {
        if (!ptr) return false;
        if (overflow_) {
            return overflow_->erase(ptr) > 0u;
        }
        for (uint8_t i = 0; i < inline_len_; ++i) {
            if (inline_[i] == ptr) {
                inline_[i] = inline_[--inline_len_];
                inline_[inline_len_] = nullptr;
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool contains(T* ptr) const noexcept {
        if (!ptr) return false;
        if (overflow_) return overflow_->contains(ptr);
        for (uint8_t i = 0; i < inline_len_; ++i) {
            if (inline_[i] == ptr) return true;
        }
        return false;
    }

    [[nodiscard]] size_t size() const noexcept {
        return overflow_ ? overflow_->size() : static_cast<size_t>(inline_len_);
    }

    [[nodiscard]] bool empty() const noexcept { return size() == 0u; }

    void clear() noexcept {
        if (overflow_) {
            overflow_->clear();
        }
        inline_len_ = 0u;
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        if (overflow_) {
            overflow_->for_each([&](T* const& p) { fn(p); });
            return;
        }
        for (uint8_t i = 0; i < inline_len_; ++i) {
            fn(inline_[i]);
        }
    }

private:
    T* inline_[InlineN]{};
    uint8_t inline_len_ = 0u;
    std::unique_ptr<stria::flat_set<T*>> overflow_;
};

// JSC-style sticky 3-state WatchpointSet: Clear -> Watched -> Invalidated.
enum class WatchpointState : uint8_t {
    Clear = 0,
    Watched = 1,
    Invalidated = 2,
};

struct CodeExtraTag {
    PyCodeObject* code = nullptr;
};

struct UnitSlot {
    std::shared_ptr<CompiledPyUnit> unit;
    bool attempted = false;
    bool invalidated = false;
};

struct ProfileDictSub {
    PyObject* dict = nullptr;
    PyObject* interned_key = nullptr; // nullptr => whole-dict wildcard
};

// ZJIT `N=4` warmup micro-profile & bailout `PolySiteTable (k <= 4)` constants.
inline constexpr uint32_t WARMUP_PROFILE_SAMPLES = 4u;
inline constexpr uint32_t POLY_SITE_MAX_TYPES = 4u;
inline constexpr uint32_t POLY_SITE_MAX_ENTRIES = 16u;
inline constexpr uint32_t PROFILE_MAX_PARAMS = 16u;

struct PolyTypeSet {
    uintptr_t type_addrs[POLY_SITE_MAX_TYPES]{};
    uint32_t type_vers[POLY_SITE_MAX_TYPES]{};
    uint8_t count = 0;
    uint8_t megamorphic = 0;
    uint16_t pad_ = 0;

    bool record(PyTypeObject* tp) noexcept {
        if (!tp) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(tp);
        const uint32_t ver = tp->tp_version_tag;
        for (uint8_t i = 0; i < count; ++i) {
            if (type_addrs[i] == addr) {
                type_vers[i] = ver;
                return false;
            }
        }
        if (count < POLY_SITE_MAX_TYPES) {
            type_addrs[count] = addr;
            type_vers[count] = ver;
            ++count;
            return true;
        }
        megamorphic = 1u;
        return false;
    }

    [[nodiscard]] bool is_monomorphic() const noexcept { return count == 1u && megamorphic == 0u; }
    [[nodiscard]] bool is_polymorphic() const noexcept { return count >= 2u || megamorphic != 0u; }
    [[nodiscard]] bool is_megamorphic() const noexcept { return megamorphic != 0u; }
};

struct PolySiteEntry {
    uint32_t bc_pc = 0;
    uint8_t op = 0;
    uint8_t pad_[3]{};
    PolyTypeSet observed{};
};

struct PolySiteTable {
    PolySiteEntry sites[POLY_SITE_MAX_ENTRIES]{};
    uint8_t count = 0;
    uint8_t overflowed = 0;
    uint16_t pad_ = 0;

    bool record_site(uint32_t bc_pc, uint8_t op, PyTypeObject* tp) noexcept {
        if (!tp) return false;
        for (uint8_t i = 0; i < count; ++i) {
            if (sites[i].bc_pc == bc_pc) {
                return sites[i].observed.record(tp);
            }
        }
        if (count < POLY_SITE_MAX_ENTRIES) {
            PolySiteEntry& s = sites[count++];
            s.bc_pc = bc_pc;
            s.op = op;
            s.observed = PolyTypeSet{};
            return s.observed.record(tp);
        }
        overflowed = 1u;
        return false;
    }

    [[nodiscard]] const PolySiteEntry* find_site(uint32_t bc_pc) const noexcept {
        for (uint8_t i = 0; i < count; ++i) {
            if (sites[i].bc_pc == bc_pc) return &sites[i];
        }
        return nullptr;
    }

    void clear() noexcept {
        count = 0u;
        overflowed = 0u;
    }
};

struct WarmupMicroProfile {
    uint8_t samples_recorded = 0;
    uint8_t observed_nargs = 0;
    uint16_t pad_ = 0;
    PolyTypeSet param_types[PROFILE_MAX_PARAMS]{};
    PolySiteTable poly_sites{};

    void record_call(
        const PyObject* const* eff_args, Py_ssize_t eff_nargs, bool force = false) noexcept {
        if (!eff_args || eff_nargs <= 0) return;
        if (!force && samples_recorded >= WARMUP_PROFILE_SAMPLES) return;
        const uint8_t n = static_cast<uint8_t>(
            eff_nargs < static_cast<Py_ssize_t>(PROFILE_MAX_PARAMS)
                ? eff_nargs
                : static_cast<Py_ssize_t>(PROFILE_MAX_PARAMS));
        if (n > observed_nargs) observed_nargs = n;
        for (uint8_t i = 0; i < n; ++i) {
            if (eff_args[i]) {
                param_types[i].record(Py_TYPE(eff_args[i]));
            }
        }
        if (samples_recorded < 255u) ++samples_recorded;
    }

    [[nodiscard]] uint64_t polymorphic_param_mask() const noexcept {
        uint64_t mask = 0ULL;
        for (uint8_t i = 0; i < observed_nargs && i < PROFILE_MAX_PARAMS; ++i) {
            if (param_types[i].is_polymorphic()) mask |= (1ULL << i);
        }
        return mask;
    }
};

// Code-level state (lifetime = `PyCodeObject*`, pooled in `SlabPool<CodeProfile, 64>`).
struct CodeProfile {
    PyCodeObject* code = nullptr;
    bool can_jit = false;
    bool has_loop = false;
    bool is_stdlib = false;
    uint8_t watcher_recompiles = 0;
    uint8_t poly_recompiles = 0;
    uint8_t fallback_hint_strikes = 0;
    uint8_t param_hint_strikes[PROFILE_MAX_PARAMS]{};
    uint64_t trusted_hint_mask = ~0ULL;     // Luau per-param 64-bit trusted hint mask
    WarmupMicroProfile micro_profile{};     // ZJIT N=4 micro-profile + PolySiteTable (k<=4)
    std::atomic<uint8_t> compiling_mask{0}; // bit 0 => slot 0, bit 1 => slot 1
    std::atomic<uint64_t> poisoned_mask{0}; // 64-bit assumption poison bitmask
    std::atomic<uint64_t> calls{0};
    UnitSlot slots[2]{}; // 0 => global JIT, 1 => explicit `@v16.jit`
    std::vector<ProfileDictSub> subscribed_dict_keys;
    InlinePtrSet<PyTypeObject, 2> subscribed_types;
    InlinePtrSet<PyFunctionObject, 2> subscribed_funcs;
    InlinePtrSet<PyFunctionObject, 1> live_funcs;
};

// Lock-free RAII single-flight compile lease preventing redundant concurrent compiles.
class CompileLease {
public:
    CompileLease() noexcept = default;
    CompileLease(CodeProfile* prof, int slot_idx) noexcept
        : prof_(prof), bit_(static_cast<uint8_t>(1u << slot_idx)) {
        if (prof_) {
            const uint8_t prev = prof_->compiling_mask.fetch_or(bit_, std::memory_order_acq_rel);
            acquired_ = ((prev & bit_) == 0u);
            if (!acquired_) prof_ = nullptr;
        }
    }
    ~CompileLease() noexcept { release(); }

    void acquire(CodeProfile* prof, int slot_idx) noexcept {
        release();
        if (prof) {
            const uint8_t bit = static_cast<uint8_t>(1u << slot_idx);
            const uint8_t prev = prof->compiling_mask.fetch_or(bit, std::memory_order_acq_rel);
            if ((prev & bit) == 0u) {
                prof_ = prof;
                bit_ = bit;
                acquired_ = true;
            }
        }
    }

    void release() noexcept {
        if (prof_ && acquired_) {
            prof_->compiling_mask.fetch_and(
                static_cast<uint8_t>(~bit_), std::memory_order_release);
            prof_ = nullptr;
            acquired_ = false;
        }
    }

    [[nodiscard]] bool acquired() const noexcept { return acquired_; }

    CompileLease(const CompileLease&) = delete;
    CompileLease& operator=(const CompileLease&) = delete;

private:
    CodeProfile* prof_ = nullptr;
    uint8_t bit_ = 0u;
    bool acquired_ = false;
};

// Value-stored function-instance binding (32 bytes, stored by value in `funcs_`).
struct FuncBinding {
    CodeProfile* profile = nullptr;          // +0
    vectorcallfunc orig_vectorcall = nullptr;// +8
    uint32_t stub_slot = ENTRY_STUB_INVALID; // +16
    uint32_t orig_func_version = 0;          // +20
    int32_t warmup_override = -1;            // +24 (< 0 => inherit global warmup)
    int8_t type_hints_override = -1;         // +28 (< 0 => inherit global type_hints)
    uint8_t explicit_jit = 0;                // +29
    uint8_t pad_[2]{};                       // +30..+31
};
static_assert(sizeof(FuncBinding) == 32u, "FuncBinding must be exactly 32 bytes");

struct BindingPartition {
    PyObject* interned_key = nullptr; // Strong ref to interned PyUnicode* key
    PyObject* expected_val = nullptr; // Identity pointer for no-op filter (never dereferenced)
    WatchpointState state = WatchpointState::Clear;
    InlinePtrSet<CodeProfile, 4> subs;
};

struct DictWatchBucket {
    InlinePtrSet<CodeProfile, 4> wildcard_subs;
    stria::flat_map<PyObject*, BindingPartition> key_parts;
};

struct TypeWatchBucket {
    WatchpointState state = WatchpointState::Clear;
    InlinePtrSet<CodeProfile, 4> subs;
};

// 3-Step Watch-Before-Read transaction node registered on `active_compiles_`.
struct PendingCompileWatch {
    std::atomic<bool> dirty{false};
    PendingCompileWatch* next = nullptr;
    PendingCompileWatch* prev = nullptr;
    InlinePtrSet<PyObject, 4> watched_dicts;
    InlinePtrSet<PyTypeObject, 4> watched_types;
    InlinePtrSet<PyFunctionObject, 4> watched_funcs;
};

struct RetiredUnit {
    uint64_t retire_epoch = 0;
    size_t code_bytes = 0;
    std::shared_ptr<CompiledPyUnit> unit;
};

struct RetiredStubSlot {
    uint64_t retire_epoch = 0;
    uint32_t slot_id = ENTRY_STUB_INVALID;
};

inline constexpr size_t RECLAIM_BATCH_UNITS = 32u;
inline constexpr size_t RECLAIM_BATCH_SLOTS = 64u;
inline constexpr size_t RECLAIM_BATCH_BYTES = 2u << 20;

struct WatcherGraphImpl {
    mutable std::mutex mu_;

    // Exact 2-variable state machine (`user_enabled_` x `disable_depth_`)
    bool user_enabled_ = false;
    uint32_t disable_depth_ = 0;
    std::atomic<bool> derived_global_active_{false};
    std::atomic<bool> user_enabled_fast_{false};

    EnableConfig config_{};
    AllocatorMode allocator_mode_ = AllocatorMode::Auto;
    std::atomic<int64_t> compile_fuel_{-1};
    std::atomic<int64_t> max_code_bytes_{-1};
    std::atomic<uint64_t> compiled_count_{0};
    std::atomic<uint64_t> type_epoch_{1};
    std::atomic<uint64_t> global_invalidation_epoch_{1};

    int dict_wid_ = -1;
    int type_wid_ = -1;
    int func_wid_ = -1;
    Py_ssize_t code_extra_idx_ = -1;
    PyObject* type_dead_cb_ = nullptr;

    SlabPool<CodeProfile, 64u> profile_pool_;
    stria::flat_map<PyCodeObject*, CodeProfile*> code_profiles_;
    stria::flat_map<PyFunctionObject*, FuncBinding> funcs_;
    stria::flat_map<PyObject*, DictWatchBucket> dict_buckets_;
    stria::flat_set<PyObject*> watched_dicts_;
    stria::flat_map<PyTypeObject*, TypeWatchBucket> type_buckets_;
    stria::flat_map<PyTypeObject*, PyObject*> watched_types_; // tp -> owned PyWeakref
    stria::flat_map<PyObject*, PyTypeObject*> weakref_to_type_;
    stria::flat_map<PyFunctionObject*, InlinePtrSet<CodeProfile, 2>> func_subscribers_;
    stria::flat_map<const CompiledPyUnit*, size_t> active_unit_bytes_;

    PendingCompileWatch* active_compiles_ = nullptr;

    std::vector<RetiredUnit> retired_units_;
    std::vector<RetiredStubSlot> retired_stub_slots_;
    std::atomic<size_t> retired_units_count_{0};
    std::atomic<size_t> retired_slots_count_{0};
    std::atomic<size_t> retired_code_bytes_{0};
    std::atomic<bool> reclaim_in_progress_{false};

    std::vector<CompiledLogEntry> compiled_log_;
    size_t total_code_bytes_ = 0;

    uint64_t reset_offset_native_calls_ = 0;
    uint64_t reset_offset_bailouts_ = 0;
    uint64_t reset_offset_invalidations_ = 0;

    // Implemented in `watcher_graph.cpp`
    [[nodiscard]] bool slot_active_locked(bool explicit_jit) const noexcept;
    [[nodiscard]] bool is_our_vectorcall_locked(
        vectorcallfunc vc, const CodeProfile* prof) const noexcept;
    [[nodiscard]] size_t unit_total_code_bytes(const CompiledPyUnit& u) const noexcept;
    void update_fast_flags_locked() noexcept;
    void sync_profile_valid_flags_locked(CodeProfile& p) noexcept;
    void apply_binding_vectorcall_locked(PyFunctionObject* fn, FuncBinding& b) noexcept;
    void apply_profile_funcs_locked(CodeProfile& p) noexcept;
    void reconcile_all_locked() noexcept;
    void unsubscribe_profile_locked(CodeProfile& p) noexcept;
    void add_func_dependency_locked(CodeProfile& p, PyFunctionObject* dep_fn) noexcept;
    void retire_slot_locked(CodeProfile& p, int slot_idx) noexcept;
    void queue_stub_slot_retire_locked(uint32_t slot_id) noexcept;
    void maybe_reclaim_retired_unlocked(bool force) noexcept;

    void register_pending_watch_locked(PendingCompileWatch* tx) noexcept;
    void unregister_pending_watch_locked(PendingCompileWatch* tx) noexcept;

    [[nodiscard]] bool ensure_dict_watched(PyObject* d) noexcept;
    [[nodiscard]] bool ensure_type_watched(PyTypeObject* tp) noexcept;
    void ensure_code_destroy_hook(PyCodeObject* co) noexcept;
    void on_code_deallocated(PyCodeObject* co) noexcept;
    void on_type_weakref_dead(PyObject* wr) noexcept;
    CodeProfile* get_or_create_profile(PyCodeObject* co, bool explicit_jit);
    void register_function(PyFunctionObject* fn, const InstrumentOptions& opts);
    void scan_dict_functions(PyObject* d, int depth);
    void scan_loaded_modules_and_frames();

    void invalidate_profile_locked(
        CodeProfile& p, PyObject* dead_dict, PyObject* dead_dict_key, PyTypeObject* dead_type,
        PyFunctionObject* dead_func, uint64_t poison_bit_mask, bool& any_inv) noexcept;
    int handle_dict_event(
        PyDict_WatchEvent ev, PyObject* d, PyObject* key, PyObject* new_val) noexcept;
    int handle_type_event(PyTypeObject* tp) noexcept;
    int handle_func_event(
        PyFunction_WatchEvent ev, PyFunctionObject* fn, PyObject* new_value) noexcept;

    // Implemented in `jit_dispatch.cpp`
    std::shared_ptr<CompiledPyUnit> compile_and_bind(
        PyFunctionObject* fn, PyCodeObject* co, const PyObject* const* eff_args,
        Py_ssize_t eff_nargs, vectorcallfunc* out_stub_vc = nullptr);
    PyObject* handle_warmup(
        PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames);
    PyObject* handle_invalidated(
        PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames);
    PyObject* handle_slow_dispatch(
        PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames,
        CompiledPyUnit* unit);
    PyObject* handle_bailout_common(
        PyFunctionObject* fn, PyCodeObject* co, PyObject* const* orig_args, size_t orig_nargsf,
        PyObject* orig_kwnames, const PyObject* const* eff_a, Py_ssize_t eff_n,
        CompiledPyUnit* unit, int64_t bcode);
};

[[nodiscard]] WatcherGraphImpl* watcher_graph_impl_ptr() noexcept;

} // namespace v16::detail
