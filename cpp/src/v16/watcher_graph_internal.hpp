#pragma once

/**
 * Private internal state shared by `watcher_graph.cpp` (state machine, CPython watchers,
 * registry, and observation API) and `jit_dispatch.cpp` (compilation, warmup/invalidation
 * trampolines, bailout handling, and direct callee queries).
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
#include <vector>

#include <ankerl/unordered_dense.h>

#include "v16/watcher_graph.hpp"

namespace v16::detail {

[[nodiscard]] uint32_t& tls_compile_depth() noexcept;

struct CompileDepthGuard {
    CompileDepthGuard() noexcept { ++tls_compile_depth(); }
    ~CompileDepthGuard() noexcept { --tls_compile_depth(); }
    CompileDepthGuard(const CompileDepthGuard&) = delete;
    CompileDepthGuard& operator=(const CompileDepthGuard&) = delete;
};

struct CodeExtraTag {
    PyCodeObject* code = nullptr;
};

struct UnitSlot {
    std::shared_ptr<CompiledPyUnit> unit;
    bool attempted = false;
    bool invalidated = false;
};

// Code-level state (lifetime = `PyCodeObject*`, freed via `v16_free_code_extra`).
struct CodeProfile {
    PyCodeObject* code = nullptr;
    bool can_jit = false;
    bool has_loop = false;
    bool is_stdlib = false;
    bool distrust_hints = false;
    uint8_t hint_strikes = 0;
    uint8_t watcher_recompiles = 0;
    std::atomic<uint64_t> calls{0};
    UnitSlot slots[2]{}; // 0 => global JIT, 1 => explicit `@v16.jit`
    std::vector<PyObject*> subscribed_dicts;
    std::vector<PyTypeObject*> subscribed_types;
    ankerl::unordered_dense::set<PyFunctionObject*> live_funcs;
};

// Function-instance binding (lifetime = `PyFunctionObject*`, freed via `PyFunction_EVENT_DESTROY`).
struct FuncBinding {
    PyFunctionObject* fn = nullptr;
    CodeProfile* profile = nullptr;
    vectorcallfunc orig_vectorcall = nullptr;
    uint32_t orig_func_version = 0;
    bool explicit_jit = false;
    int64_t warmup_override = -1;
    int8_t type_hints_override = -1;
};

struct RetiredUnit {
    uint64_t retire_epoch = 0;
    std::shared_ptr<CompiledPyUnit> unit;
};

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

    ankerl::unordered_dense::map<PyCodeObject*, std::unique_ptr<CodeProfile>> code_profiles_;
    ankerl::unordered_dense::map<PyFunctionObject*, std::unique_ptr<FuncBinding>> funcs_;
    ankerl::unordered_dense::map<PyObject*, ankerl::unordered_dense::set<CodeProfile*>> dict_subscribers_;
    ankerl::unordered_dense::set<PyObject*> watched_dicts_;
    ankerl::unordered_dense::map<PyTypeObject*, ankerl::unordered_dense::set<CodeProfile*>> type_subscribers_;
    ankerl::unordered_dense::set<PyTypeObject*> watched_types_;
    ankerl::unordered_dense::map<const CompiledPyUnit*, size_t> active_unit_bytes_;

    std::vector<RetiredUnit> retired_units_;
    std::vector<CompiledLogEntry> compiled_log_;
    size_t total_code_bytes_ = 0;

    uint64_t dead_units_native_calls_ = 0;
    uint64_t reset_offset_native_calls_ = 0;
    uint64_t reset_offset_bailouts_ = 0;
    uint64_t reset_offset_invalidations_ = 0;

    // Implemented in `watcher_graph.cpp`
    [[nodiscard]] bool slot_active_locked(bool explicit_jit) const noexcept;
    [[nodiscard]] bool is_our_vectorcall_locked(vectorcallfunc vc, const CodeProfile* prof) const noexcept;
    [[nodiscard]] size_t unit_total_code_bytes(const CompiledPyUnit& u) const noexcept;
    void update_fast_flags_locked() noexcept;
    void sync_profile_valid_flags_locked(CodeProfile& p) noexcept;
    void apply_binding_vectorcall_locked(FuncBinding& b) noexcept;
    void apply_profile_funcs_locked(CodeProfile& p) noexcept;
    void reconcile_all_locked() noexcept;
    void unsubscribe_profile_locked(CodeProfile& p) noexcept;
    void retire_slot_locked(UnitSlot& s) noexcept;
    void collect_reclaimable_locked(std::vector<std::shared_ptr<CompiledPyUnit>>& out_drop) noexcept;

    [[nodiscard]] bool ensure_dict_watched(PyObject* d) noexcept;
    [[nodiscard]] bool ensure_type_watched(PyTypeObject* tp) noexcept;
    void ensure_code_destroy_hook(PyCodeObject* co) noexcept;
    void on_code_deallocated(PyCodeObject* co) noexcept;
    CodeProfile* get_or_create_profile(PyCodeObject* co, bool explicit_jit);
    void register_function(PyFunctionObject* fn, const InstrumentOptions& opts);
    void scan_dict_functions(PyObject* d, int depth);
    void scan_loaded_modules_and_frames();

    void invalidate_profiles_locked(const std::vector<CodeProfile*>& subs, PyObject* dead_dict, bool& any_inv) noexcept;
    int handle_dict_event(PyDict_WatchEvent ev, PyObject* d) noexcept;
    int handle_type_event(PyTypeObject* tp) noexcept;
    int handle_func_event(PyFunction_WatchEvent ev, PyFunctionObject* fn, PyObject* new_value) noexcept;

    // Implemented in `jit_dispatch.cpp`
    std::shared_ptr<CompiledPyUnit> compile_and_bind(
        PyFunctionObject* fn, PyCodeObject* co, const PyObject* const* eff_args, Py_ssize_t eff_nargs);
    PyObject* handle_warmup(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames);
    PyObject* handle_invalidated(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames);
    PyObject* handle_slow_dispatch(
        PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, CompiledPyUnit* unit);
    PyObject* handle_bailout_common(
        PyFunctionObject* fn, PyCodeObject* co,
        PyObject* const* orig_args, size_t orig_nargsf, PyObject* orig_kwnames,
        const PyObject* const* eff_a, Py_ssize_t eff_n, CompiledPyUnit* unit, int64_t bcode);
};

[[nodiscard]] WatcherGraphImpl* watcher_graph_impl_ptr() noexcept;

} // namespace v16::detail
