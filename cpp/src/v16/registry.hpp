// SPDX-License-Identifier: MIT
#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>
#include <cpython/funcobject.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include <stria/flat_map.hpp>

#include "substrate/runtime/code_pool.hpp"

namespace v16::py {

/// Lock-free specialization signature entry inside FnMeta::sig_table.
struct alignas(32) SigSlot {
    std::atomic<uint64_t>                  key_bits{0};
    std::atomic<uint64_t>                  entry_pc{0};
    std::atomic<substrate::compiled_unit*> unit{nullptr};
    uint8_t                                arity{0};
    uint8_t                                ret_count{1};
    uint8_t                                padding[6]{};
};
static_assert(sizeof(SigSlot) == 32);

/// Cache-line-padded native call counter stripe.
struct alignas(64) CounterStripe {
    std::atomic<uint64_t> count{0};
};

/// Cache-line-aligned per-function metadata owned by the 16-shard registry.
struct alignas(64) FnMeta {
    PyFunctionObject*     fn{};
    PyCodeObject*         watched_code{};
    vectorcallfunc        stock_vectorcall{};
    vectorcallfunc        stub_vectorcall{nullptr};
    std::atomic<int32_t>  warmup_override{-1};
    std::atomic<uint64_t> rejected_param_keys[4]{};
    CounterStripe         native_stripes[64]{};
    std::atomic<uint64_t> warmup_calls{0};
    std::atomic<uint64_t> native_calls{0};
    std::atomic<uint64_t> bailout_calls{0};
    std::atomic<uint64_t> dep_epoch{1};
    std::atomic<uint64_t> deopt_count{0};
    std::atomic<bool>     compiling{false};
    std::atomic<bool>     demoted{false};
    std::atomic<bool>     verifying{false};
    std::atomic<bool>     destroyed{false};
    FnMeta*               next_retired{nullptr};
    SigSlot               sig_table[4]{};

    [[nodiscard]] uint64_t total_native_calls() const noexcept;
};
static_assert(alignof(FnMeta) == 64);

using MetaVectorcallFn
    = PyObject* (*)(PyObject*, PyObject* const*, size_t, PyObject*, FnMeta*) noexcept;

/// Per-thread hazard slot protecting a compiled unit during native execution.
struct alignas(64) ThreadCallSlot {
    std::atomic<substrate::compiled_unit*> active_unit{nullptr};
    uint32_t                               stripe_idx{0};
    bool                                   exclusive_stripe{false};
    ThreadCallSlot*                        next{nullptr};
};

/// Return the current thread's registered native-call slot.
[[nodiscard]] ThreadCallSlot& current_thread_call_slot() noexcept;

/// Return whether expedited membarrier registration succeeded.
[[nodiscard]] bool membarrier_fast_path_enabled() noexcept;

/// Stack-owned deferred release buffer drained strictly after PyMutex_Unlock.
struct DeferredReleaseBatch {
    substrate::compiled_unit* units[64]{};
    PyObject*                 objects[64]{};
    size_t                    unit_count{0};
    size_t                    object_count{0};
};

/// Release all deferred compiled_unit pins and PyObject references outside locks.
void drain_deferred_releases(DeferredReleaseBatch& batch) noexcept;

/// Publish a vectorcall entry point without triggering free-threaded stop-the-world.
void publish_vectorcall(PyFunctionObject* fn, vectorcallfunc target) noexcept;

/// Return whether process-wide JIT calls are currently enabled.
[[nodiscard]] bool process_jit_enabled() noexcept;

/// Return whether verification may execute while global JIT is disabled.
[[nodiscard]] bool process_verification_allowed() noexcept;

/// Publish the process-wide JIT enabled state.
void set_process_jit_enabled(
    bool enabled, int32_t warmup = -1, bool verification_allowed = true
) noexcept;

/// Attach one function to the process-wide vectorcall registry.
[[nodiscard]] FnMeta* register_process_function(PyFunctionObject* fn) noexcept;

/// Register CPython dict, type, and function watchers for the 16-shard registry.
void init_registry_watchers();

/// Clear CPython watchers and detach all active compiled units on shutdown.
void shutdown_registry_watchers();

/// Reset child PyMutex bytes, clear compiling latches, and re-register watchers after fork.
void reinit_registry_after_fork_child();

/// Lookup or insert FnMeta for fn and publish trampoline_fn on first registration.
[[nodiscard]] FnMeta* ensure_fn_meta(PyFunctionObject* fn, vectorcallfunc trampoline_fn) noexcept;

/// Register metadata and publish an RX metadata-specialized vectorcall stub.
[[nodiscard]] FnMeta* ensure_fn_meta_fast(
    PyFunctionObject* fn, MetaVectorcallFn meta_target, vectorcallfunc fallback_trampoline
) noexcept;

/// Lookup existing FnMeta for fn in its hash shard (nullptr if unregistered).
[[nodiscard]] FnMeta* lookup_fn_meta(PyFunctionObject* fn) noexcept;

/// Transfer ownership of a newly compiled unit (pin_count >= 1) into a free SigSlot.
[[nodiscard]] bool install_sig_slot(
    FnMeta*                   meta,
    uint64_t                  key_bits,
    substrate::compiled_unit* unit,
    uint8_t                   arity,
    uint8_t                   ret_count
) noexcept;

/// Detach all SigSlots on meta, bump dep_epoch, and optionally restore stock vectorcall.
void invalidate_fn_meta(FnMeta* meta, bool demote = false) noexcept;

/// Subscribe meta to invalidation on mutations/clones of dict_obj.
[[nodiscard]] bool subscribe_dict_watch(PyObject* dict_obj, FnMeta* meta) noexcept;

/// Subscribe meta to invalidation on attribute mutations of tp.
[[nodiscard]] bool subscribe_type_watch(PyTypeObject* tp, FnMeta* meta) noexcept;

/// Count functions currently holding at least one live compiled SigSlot.
[[nodiscard]] size_t registry_compiled_fn_count() noexcept;

}   // namespace v16::py
