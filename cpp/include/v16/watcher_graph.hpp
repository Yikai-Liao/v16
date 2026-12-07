#pragma once

/**
 * Thread-safe push-invalidation WatcherGraph, 2-variable enablement state machine,
 * direct `fn->vectorcall` binding, sharded execution counters, and epoch reclamation.
 *
 * Hides:
 *   - CPython Dict, Type, and Function (including `PyFunction_EVENT_DESTROY`) watchers;
 *   - The exact 2-variable state machine (`user_enabled` x `disable_depth`) under `mu_`;
 *   - Atomic `fn->vectorcall` and `CompiledPyUnit::hot.valid_flag` swapping across GIL 3.15
 *     and free-threaded 3.15t (`std::atomic_ref<vectorcallfunc>` release stores);
 *   - Per-unit compiled `VectorcallEntry` native thunks eliminating steady-state C++
 *     `jit_trampoline`, `PyUnstable_Code_GetExtra`, and hot-path epoch/enable polling;
 *   - `thread_local` sharded runtime counters aggregated on `stats()`;
 *   - Epoch-deferred `CompiledPyUnit` / `FuncBinding` retirement safe under re-entrant
 *     invalidation and concurrent 3.15t callers.
 *
 * Caller contract:
 *   Call `install_cpython_watchers()` once in `PyInit__v16`. All public methods are safe to
 *   call from any Python thread (GIL or 3.15t) and never leak C++ exceptions across C-API.
 *
 * Failure semantics:
 *   Unsupported or over-budget functions silently fall back to `orig_vectorcall` (stock
 *   CPython execution). All watcher hooks return 0 without leaving stale Python errors.
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "substrate/arch_traits.hpp"
#include "v16/flat_ssa.hpp"

namespace v16 {

enum class AllocatorMode : uint8_t {
    Auto = 0,
    Stock = 1,
    Manual = 2,
};

[[nodiscard]] const char* allocator_mode_name(AllocatorMode mode) noexcept;
[[nodiscard]] bool parse_allocator_mode(const char* name, AllocatorMode& out_mode) noexcept;

struct EnableConfig {
    uint64_t warmup = 8;
    bool type_hints = true;
    bool parallel_loops = false;
};

struct InstrumentOptions {
    int64_t warmup = -1;     // < 0 => inherit global warmup
    int8_t type_hints = -1;  // < 0 => inherit global type_hints; 0/1 => explicit override
    bool explicit_jit = false;
};

struct VerifyToken {
    bool existed = false;
    bool was_explicit = false;
    int64_t prev_warmup = -1;
    int8_t prev_type_hints = -1;
};

struct CompiledLogEntry {
    uint64_t seq = 0;
    std::string qualname;
    std::string filename;
    uint32_t lineno = 0;
    size_t code_bytes = 0;
    bool used_hints = false;
};

struct InspectSnapshot {
    bool found = false;
    bool compiled = false;
    bool active = false;
    bool explicit_jit = false;
    bool vectorcall_bound = false;
    bool invalidated = false;
    uint64_t warmup_calls = 0;
    size_t watched_dicts_count = 0;
    size_t watched_types_count = 0;
    size_t vectorcall_thunk_bytes = 0;
    uint64_t trusted_hint_mask = ~0ULL;
    uint64_t param_poly_mask = 0ULL;
    uint8_t warmup_profile_samples = 0;
    uint8_t poly_site_count = 0;
    std::shared_ptr<CompiledPyUnit> unit;
};

struct RuntimeStatsSnapshot {
    bool enabled = false;
    bool user_enabled = false;
    uint32_t disable_depth = 0;
    uint64_t warmup_threshold = 8;
    bool type_hints = true;
    bool parallel_loops = false;
    uint64_t compiled_functions = 0;
    size_t tracked_functions = 0;
    size_t active_functions = 0;
    size_t retired_units_pending = 0;
    size_t watched_dicts = 0;
    size_t watched_types = 0;
    int64_t compile_fuel = -1;
    int64_t max_code_bytes = -1;
    size_t total_code_bytes = 0;
    AllocatorMode allocator_mode = AllocatorMode::Auto;
    uint64_t native_calls = 0;
    uint64_t bailouts = 0;
    uint64_t watcher_invalidations = 0;
    bool free_threaded = false;
    bool gil_enabled = true;
};

namespace detail {
struct WatcherGraphImpl;
} // namespace detail

class WatcherGraph {
public:
    static WatcherGraph& instance() noexcept;

    void install_cpython_watchers() noexcept;

    void enable(const EnableConfig& cfg);
    void disable() noexcept;
    [[nodiscard]] bool is_enabled() const noexcept;

    void enter_disabled() noexcept;
    void exit_disabled() noexcept;

    void instrument_function(PyFunctionObject* fn, const InstrumentOptions& opts);

    [[nodiscard]] VerifyToken begin_verify_function(PyFunctionObject* fn);
    void end_verify_function(PyFunctionObject* fn, const VerifyToken& token) noexcept;

    [[nodiscard]] InspectSnapshot inspect_function(PyFunctionObject* fn);
    [[nodiscard]] RuntimeStatsSnapshot stats(bool reset = false);
    [[nodiscard]] std::vector<CompiledLogEntry> compiled_units() const;

    void set_compile_fuel(int64_t limit) noexcept;
    void set_max_code_bytes(int64_t limit) noexcept;
    void set_allocator_mode(AllocatorMode mode) noexcept;
    [[nodiscard]] AllocatorMode allocator_mode() const noexcept;

    [[nodiscard]] std::shared_ptr<CompiledPyUnit> compile_dry_run(
        PyFunctionObject* fn, PyObject* const* args, Py_ssize_t nargs,
        v16::substrate::TargetArch arch, bool allow_type_hints);

    [[nodiscard]] uint64_t type_watcher_epoch() const noexcept;
    bool query_direct_callee(
        PyFunctionObject* fn, int32_t total_args,
        JitNativeEntryFn& out_entry, std::shared_ptr<CompiledPyUnit>& out_unit,
        int32_t& out_state, vectorcallfunc* out_orig_vc = nullptr) noexcept;
    bool ensure_1arg_unit(
        PyFunctionObject* fn, PyObject* sample_arg,
        std::shared_ptr<CompiledPyUnit>& out_unit) noexcept;
    [[nodiscard]] vectorcallfunc lookup_orig_vectorcall(PyFunctionObject* fn) const noexcept;

    void try_reclaim_retired() noexcept;

    // 3-Step Watch-Before-Read transaction helpers for compiler passes (fail-closed on wid < 0).
    [[nodiscard]] bool watch_before_read_dict(PyObject* d) noexcept;
    [[nodiscard]] bool watch_before_read_type(PyTypeObject* tp) noexcept;
    [[nodiscard]] bool watch_before_read_func(PyFunctionObject* fn) noexcept;
    [[nodiscard]] bool is_dict_key_invalidated(PyObject* d, PyObject* key) const noexcept;
    [[nodiscard]] bool watched_dict_lookup(
        PyObject* d, PyObject* key, PyObject*& out_strong_val) noexcept;
    [[nodiscard]] bool has_active_watchers() const noexcept;

private:
    WatcherGraph();
    ~WatcherGraph() = delete;
    WatcherGraph(const WatcherGraph&) = delete;
    WatcherGraph& operator=(const WatcherGraph&) = delete;

    detail::WatcherGraphImpl* impl_;
};

} // namespace v16
