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

/// Stack-owned deferred release buffer drained strictly after PyMutex_Unlock.
struct DeferredReleaseBatch {
    substrate::compiled_unit* units[64]{};
    size_t                    unit_count{0};
};

[[nodiscard]] ThreadCallSlot& current_thread_call_slot() noexcept;
[[nodiscard]] bool            membarrier_fast_path_enabled() noexcept;
void                          drain_deferred_releases(DeferredReleaseBatch& batch) noexcept;
void                          publish_vectorcall(PyFunctionObject* fn, vectorcallfunc dst) noexcept;
[[nodiscard]] bool            process_jit_enabled() noexcept;
[[nodiscard]] bool            process_verification_allowed() noexcept;
void set_process_jit_enabled(bool on, int32_t warmup = -1, bool allow_verify = true) noexcept;
[[nodiscard]] FnMeta* register_process_function(PyFunctionObject* fn) noexcept;
void                  init_registry_watchers();
[[nodiscard]] FnMeta* ensure_fn_meta_fast(
    PyFunctionObject* fn, MetaVectorcallFn meta_target, vectorcallfunc fallback
) noexcept;
[[nodiscard]] FnMeta* lookup_fn_meta(PyFunctionObject* fn) noexcept;
[[nodiscard]] bool    install_sig_slot(
    FnMeta* meta, uint64_t key, substrate::compiled_unit* u, uint8_t arity, uint8_t rets
) noexcept;
void                 invalidate_fn_meta(FnMeta* meta, bool demote = false) noexcept;
[[nodiscard]] bool   subscribe_dict_watch(PyObject* dict_obj, FnMeta* meta) noexcept;
[[nodiscard]] size_t registry_compiled_fn_count() noexcept;

}   // namespace v16::py
