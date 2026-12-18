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

struct alignas(32) SigSlot {
    std::atomic<uint64_t>                  key_bits{0}, entry_pc{0};
    std::atomic<substrate::compiled_unit*> unit{nullptr};
};
static_assert(sizeof(SigSlot) == 32);

struct alignas(64) CounterStripe {
    std::atomic<uint64_t> count{0};
};

struct alignas(64) FnMeta {
    PyFunctionObject*     fn{};
    vectorcallfunc        stock_vectorcall{}, stub_vectorcall{nullptr};
    std::atomic<int32_t>  warmup_override{-1};
    std::atomic<uint64_t> rejected_param_keys[4]{};
    CounterStripe         native_stripes[64]{};
    std::atomic<uint64_t> warmup_calls{0}, native_calls{0}, bailout_calls{0};
    std::atomic<uint64_t> dep_epoch{1}, deopt_count{0};
    std::atomic<bool>     compiling{false}, demoted{false}, verifying{false};
    FnMeta*               next_retired{nullptr};
    SigSlot               sig_table[4]{};

    [[nodiscard]] uint64_t total_native_calls() const noexcept;
};
static_assert(alignof(FnMeta) == 64);

using MetaVectorcallFn
    = PyObject* (*)(PyObject*, PyObject* const*, size_t, PyObject*, FnMeta*) noexcept;

struct alignas(64) ThreadCallSlot {
    std::atomic<substrate::compiled_unit*> active_unit{nullptr};
    uint32_t                               stripe_idx{0};
    bool                                   exclusive_stripe{false};
    ThreadCallSlot*                        next{nullptr};
};

extern __thread ThreadCallSlot*      g_tls_slot __attribute__((tls_model("initial-exec")));
[[nodiscard]] inline ThreadCallSlot* cached_thread_call_slot() noexcept { return g_tls_slot; }

struct DeferredReleaseBatch {
    substrate::compiled_unit* units[64]{};
    size_t                    unit_count{0};
};

struct RegistryStats {
    size_t   compiled_fns{0};
    uint64_t native_calls{0}, bailout_calls{0};
};

[[nodiscard]] ThreadCallSlot& current_thread_call_slot() noexcept;
extern bool                   g_membarrier_ok;
extern std::atomic<bool>      process_enabled, verify_allowed;
[[nodiscard]] inline bool     membarrier_fast_path_enabled() noexcept { return g_membarrier_ok; }
[[nodiscard]] inline bool     process_jit_enabled() noexcept {
    return process_enabled.load(std::memory_order_acquire);
}
[[nodiscard]] inline bool process_verification_allowed() noexcept {
    return verify_allowed.load(std::memory_order_acquire);
}
void drain_deferred_releases(DeferredReleaseBatch& batch) noexcept;
void publish_vectorcall(PyFunctionObject* fn, vectorcallfunc dst) noexcept;
void set_process_jit_enabled(bool on, int32_t warmup = -1, bool allow_verify = true) noexcept;
[[nodiscard]] FnMeta* register_process_function(PyFunctionObject* fn) noexcept;
void                  init_registry_watchers();
[[nodiscard]] FnMeta* ensure_fn_meta_fast(
    PyFunctionObject* fn, MetaVectorcallFn meta_target, vectorcallfunc fallback
) noexcept;
[[nodiscard]] FnMeta* lookup_fn_meta(PyFunctionObject* fn) noexcept;
struct DictBinding {
    PyObject* key{};
    PyObject* value{};
};
/// Publish only if the dependency epoch and optional builtin binding still match.
[[nodiscard]] bool install_sig_slot(
    FnMeta*                   meta,
    uint64_t                  key,
    substrate::compiled_unit* u,
    uint64_t                  expected_epoch,
    DictBinding               builtin = {}
) noexcept;
void invalidate_fn_meta(FnMeta* meta, bool demote = false) noexcept;
/// Retain an optional dependency key until invalidation or function destruction.
[[nodiscard]] bool subscribe_dict_watch(
    PyObject* dict_obj, FnMeta* meta, PyObject* key = nullptr
) noexcept;
[[nodiscard]] RegistryStats registry_collect_stats(bool reset = false) noexcept;

}   // namespace v16::py
