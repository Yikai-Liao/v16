// SPDX-License-Identifier: MIT
#include "vectorcall_dispatch.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "runtime_bridge.hpp"
#include "substrate/abi.hpp"
#include "substrate/prim/lower.hpp"

namespace v16::py {
namespace {

std::atomic<WarmupCompileHook> warmup_compile_hook{nullptr};

template<size_t Mask, size_t... I>
uint32_t call_mask(
    void*                pc,
    const int64_t*       ints,
    const double*        fps,
    prim::prim_call_out* out,
    std::index_sequence<I...>
) noexcept {
    using Fn = uint32_t (*)(
        std::conditional_t<((Mask >> I) & 1u) != 0u, double, uint64_t>..., prim::prim_call_out*
    );
    return reinterpret_cast<Fn>(pc)(
        ([&]() noexcept {
            if constexpr (((Mask >> I) & 1u) != 0u)
                return fps[I];
            else
                return uint64_t(ints[I]);
        }())...,
        out
    );
}

template<size_t Arity, size_t... M>
uint32_t select_mask(
    size_t               mask,
    void*                pc,
    const int64_t*       ints,
    const double*        fps,
    prim::prim_call_out* out,
    std::index_sequence<M...>
) noexcept {
    uint32_t   res = V16_STATUS_EXC;
    const bool hit
        = ((mask == M ?
                (res = call_mask<M>(pc, ints, fps, out, std::make_index_sequence<Arity>{}), true) :
                false)
           || ...);
    return hit ? res : V16_STATUS_EXC;
}

uint32_t dispatch_native(
    size_t               arity,
    size_t               mask,
    void*                pc,
    const int64_t*       ints,
    const double*        fps,
    prim::prim_call_out* out
) noexcept {
    switch (arity) {
    case 0: return select_mask<0>(mask, pc, ints, fps, out, std::make_index_sequence<1>{});
    case 1: return select_mask<1>(mask, pc, ints, fps, out, std::make_index_sequence<2>{});
    case 2: return select_mask<2>(mask, pc, ints, fps, out, std::make_index_sequence<4>{});
    case 3: return select_mask<3>(mask, pc, ints, fps, out, std::make_index_sequence<8>{});
    case 4: return select_mask<4>(mask, pc, ints, fps, out, std::make_index_sequence<16>{});
    default: return V16_STATUS_EXC;
    }
}

PyObject* box_native_ret(prim::val_rep ret, prim::val_slot s) noexcept {
    if (ret == prim::val_rep::i64) return reinterpret_cast<PyObject*>(uintptr_t(py_box_i64(s.i64)));
    if (ret == prim::val_rep::f64) return reinterpret_cast<PyObject*>(uintptr_t(py_box_f64(s.f64)));
    if (ret == prim::val_rep::bool_) return Py_NewRef(s.u64 ? Py_True : Py_False);
    if (ret == prim::val_rep::obj_ref) return reinterpret_cast<PyObject*>(s.obj_ref);
    PyErr_SetString(PyExc_RuntimeError, "unsupported native return representation");
    return nullptr;
}

PyObject* try_run_slots(
    FnMeta*              meta,
    uint64_t             prefix,
    size_t               nargs,
    const prim::val_rep* reps,
    const int64_t*       ints,
    const double*        fps,
    bool&                attempted,
    bool&                detached
) noexcept {
    constexpr uint64_t kRetMask = UINT64_C(0x7f) << 8;
    size_t             fp_mask  = 0;
    for (size_t i = 0; i < nargs; ++i)
        if (prim::is_fp_rep(reps[i])) fp_mask |= size_t{1} << i;

    for (SigSlot& slot : meta->sig_table) {
        const uint64_t key = slot.key_bits.load(std::memory_order_acquire);
        if (key == 0 || (key & ~kRetMask) != prefix) continue;
        auto* unit = slot.unit.load(std::memory_order_acquire);
        if (!unit) continue;
        ThreadCallSlot& rd = current_thread_call_slot();
        if (membarrier_fast_path_enabled()) {
            rd.active_unit.store(unit, std::memory_order_relaxed);
            std::atomic_signal_fence(std::memory_order_seq_cst);
        } else {
            rd.active_unit.store(unit, std::memory_order_seq_cst);
        }
        void* pc
            = reinterpret_cast<void*>(uintptr_t(slot.entry_pc.load(std::memory_order_acquire)));
        if (!pc) pc = unit->entry_ptrs[0];
        if (!pc || slot.unit.load(std::memory_order_acquire) != unit
            || unit->detached.load(std::memory_order_acquire) != 0) {
            rd.active_unit.store(nullptr, std::memory_order_relaxed);
            continue;
        }
        prim::prim_call_out out{};
        attempted             = true;
        const uint32_t status = dispatch_native(nargs, fp_mask, pc, ints, fps, &out);
        rd.active_unit.store(nullptr, std::memory_order_relaxed);
        if (status == V16_STATUS_OK) {
            auto& cnt = meta->native_stripes[rd.stripe_idx].count;
            if (rd.exclusive_stripe)
                cnt.store(cnt.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
            else
                cnt.fetch_add(1, std::memory_order_relaxed);
            return box_native_ret(unpack_sig_slot_ret_rep(key), out.rets[0]);
        }
        if (status == V16_STATUS_BOXED) {
            if (meta->deopt_count.fetch_add(1, std::memory_order_relaxed) + 1 >= 2)
                invalidate_fn_meta(meta, true);
            return reinterpret_cast<PyObject*>(uintptr_t(out.rets[0].obj_ref));
        }
        if (status == V16_STATUS_DETACHED) {
            meta->bailout_calls.fetch_add(1, std::memory_order_relaxed);
            detached = true;
            return nullptr;
        }
        meta->deopt_count.fetch_add(1, std::memory_order_relaxed);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "native dispatch failed");
        return nullptr;
    }
    return nullptr;
}

}   // namespace

/// Classify exact Python scalar arguments and copy their unboxed payloads.
bool classify_and_unbox_args(
    PyObject* const*         args,
    size_t                   nargs,
    std::span<prim::val_rep> reps,
    std::span<int64_t>       i64,
    std::span<double>        f64
) noexcept {
    if (nargs > 8 || nargs > reps.size() || nargs > i64.size() || nargs > f64.size()) return false;
    for (size_t n = 0; n < nargs; ++n) {
        PyObject* a = args[n];
        if (PyFloat_CheckExact(a)) {
            reps[n] = prim::val_rep::f64;
            f64[n]  = PyFloat_AS_DOUBLE(a);
        } else if (PyBool_Check(a)) {
            reps[n] = prim::val_rep::bool_;
            i64[n]  = a == Py_True ? 1 : 0;
        } else if (PyLong_CheckExact(a)) {
            const auto* lo = reinterpret_cast<const PyLongObject*>(a);
            if (PyUnstable_Long_IsCompact(lo)) {
                reps[n] = prim::val_rep::i64;
                i64[n]  = int64_t(PyUnstable_Long_CompactValue(lo));
            } else {
                int             ovf = 0;
                const long long v   = PyLong_AsLongLongAndOverflow(a, &ovf);
                if (ovf == 0 && !(v == -1 && PyErr_Occurred())) {
                    reps[n] = prim::val_rep::i64;
                    i64[n]  = int64_t(v);
                } else {
                    PyErr_Clear();
                    reps[n] = prim::val_rep::obj_ref;
                    i64[n]  = reinterpret_cast<int64_t>(a);
                }
            }
        } else {
            reps[n] = prim::val_rep::obj_ref;
            i64[n]  = reinterpret_cast<int64_t>(a);
        }
    }
    return true;
}

/// Pack parameter and return representations into a SigSlot lookup key.
uint64_t pack_sig_slot_key(std::span<const prim::val_rep> reps, prim::val_rep ret) noexcept {
    const auto s = prim::compute_sig_key(reps, uint8_t(ret) | 0x80u);
    return (UINT64_C(1) << 63) | uint64_t(s.arity) | (uint64_t(s.call_flags) << 8)
           | (uint64_t(s.first8_reps) << 16) | (uint64_t(s.overflow_hash) << 48);
}

/// Extract return representation encoded in a SigSlot key.
prim::val_rep unpack_sig_slot_ret_rep(uint64_t key) noexcept {
    return static_cast<prim::val_rep>((key >> 8) & 0x7fu);
}

/// Configure warmup compiler hook invoked once call threshold is reached.
void set_warmup_compile_hook(WarmupCompileHook hook) noexcept {
    warmup_compile_hook.store(hook, std::memory_order_release);
}

/// Invoke metadata-specialized vectorcall trampoline.
PyObject* jit_vectorcall_meta(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, FnMeta* meta
) noexcept {
    if (!meta || !meta->stock_vectorcall) {
        PyErr_SetString(PyExc_RuntimeError, "missing JIT function metadata");
        return nullptr;
    }
    auto         fb    = [&]() { return meta->stock_vectorcall(callable, args, nargsf, kwnames); };
    const size_t nargs = PyVectorcall_NARGS(nargsf);
    if (!process_jit_enabled()
        && !(meta->verifying.load(std::memory_order_acquire) && process_verification_allowed()))
        return fb();
    if (kwnames || nargs > 4 || meta->demoted.load(std::memory_order_relaxed)) return fb();

    std::array<prim::val_rep, 4> reps{};
    std::array<int64_t, 4>       ints{};
    std::array<double, 4>        fps{};
    if (!classify_and_unbox_args(args, nargs, reps, ints, fps)) return fb();

    uint64_t f8 = 0;
    for (size_t i = 0; i < nargs; ++i) f8 |= (uint64_t(reps[i]) & 0xFu) << (4u * i);
    const uint64_t prefix
        = (UINT64_C(1) << 63) | uint64_t(nargs) | (UINT64_C(0x80) << 8) | (f8 << 16);

    bool attempted = false, detached = false;
    if (PyObject* r = try_run_slots(
            meta, prefix, nargs, reps.data(), ints.data(), fps.data(), attempted, detached
        ))
        return r;
    if (detached) return fb();
    if (attempted) return nullptr;

    const uint64_t calls = meta->warmup_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    const int32_t  ov    = meta->warmup_override.load(std::memory_order_relaxed);
    auto           hook  = warmup_compile_hook.load(std::memory_order_acquire);
    if (hook && calls >= (ov >= 0 ? uint64_t(ov) : 2u)) {
        (void)hook(meta, {reps.data(), nargs});
        if (PyObject* r = try_run_slots(
                meta, prefix, nargs, reps.data(), ints.data(), fps.data(), attempted, detached
            ))
            return r;
        if (detached) return fb();
        if (attempted) return nullptr;
    }
    return fb();
}

/// Fallback vectorcall trampoline looking up FnMeta dynamically.
PyObject* py_vectorcall_trampoline(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames
) noexcept {
    FnMeta* m = lookup_fn_meta(reinterpret_cast<PyFunctionObject*>(callable));
    return m ? jit_vectorcall_meta(callable, args, nargsf, kwnames, m) :
               PyObject_Vectorcall(callable, args, nargsf, kwnames);
}

}   // namespace v16::py
