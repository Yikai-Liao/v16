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

template<size_t M, size_t... I>
uint32_t invoke_mask(
    void* pc, const int64_t* iv, const double* fv, prim::prim_call_out* o, std::index_sequence<I...>
) noexcept {
    auto pick = [&]<size_t K>() noexcept {
        if constexpr (((M >> K) & 1u) != 0u)
            return fv[K];
        else
            return uint64_t(iv[K]);
    };
    using Fn = uint32_t (*)(
        std::conditional_t<((M >> I) & 1u) != 0u, double, uint64_t>..., prim::prim_call_out*
    );
    return reinterpret_cast<Fn>(pc)(pick.template operator()<I>()..., o);
}

template<size_t A, size_t M = 0>
uint32_t select_mask(
    size_t mask, void* pc, const int64_t* iv, const double* fv, prim::prim_call_out* o
) noexcept {
    if (mask == M) return invoke_mask<M>(pc, iv, fv, o, std::make_index_sequence<A>{});
    if constexpr (M + 1u < (size_t{1} << A)) return select_mask<A, M + 1u>(mask, pc, iv, fv, o);
    return V16_STATUS_EXC;
}

uint32_t dispatch_native(
    size_t arity, size_t mask, void* pc, const int64_t* iv, const double* fv, prim::prim_call_out* o
) noexcept {
    switch (arity) {
    case 0: return select_mask<0>(mask, pc, iv, fv, o);
    case 1: return select_mask<1>(mask, pc, iv, fv, o);
    case 2: return select_mask<2>(mask, pc, iv, fv, o);
    case 3: return select_mask<3>(mask, pc, iv, fv, o);
    case 4: return select_mask<4>(mask, pc, iv, fv, o);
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

struct UnboxedCall {
    size_t                       n   = 0;
    uint64_t                     pfx = 0;
    std::array<prim::val_rep, 4> reps{};
    std::array<int64_t, 4>       ints{};
    std::array<double, 4>        fps{};
};

PyObject* try_run_slots(
    FnMeta* meta, const UnboxedCall& c, bool& attempted, bool& detached
) noexcept {
    constexpr uint64_t kRetMask = UINT64_C(0x7f) << 8;
    constexpr auto     acq = std::memory_order_acquire, rlx = std::memory_order_relaxed;
    size_t             fp_mask = 0;
    for (size_t i = 0; i < c.n; ++i)
        if (prim::is_fp_rep(c.reps[i])) fp_mask |= size_t{1} << i;

    for (SigSlot& slot : meta->sig_table) {
        const uint64_t key = slot.key_bits.load(acq);
        if (key == 0 || (key & ~kRetMask) != c.pfx) continue;
        auto* unit = slot.unit.load(acq);
        if (!unit) continue;
        ThreadCallSlot& rd = current_thread_call_slot();
        if (membarrier_fast_path_enabled()) {
            rd.active_unit.store(unit, rlx);
            std::atomic_signal_fence(std::memory_order_seq_cst);
        } else {
            rd.active_unit.store(unit, std::memory_order_seq_cst);
        }
        const auto ep = uint32_t(meta->dep_epoch.load(acq));
        void*      pc = reinterpret_cast<void*>(uintptr_t(slot.entry_pc.load(acq)));
        if (!pc) pc = unit->entry_ptrs[0];
        if (!pc || slot.unit.load(acq) != unit || unit->detached.load(acq) != 0
            || unit->expected_dep_epoch != ep) {
            rd.active_unit.store(nullptr, rlx);
            continue;
        }
        prim::prim_call_out out{};
        attempted = true;
        const uint32_t status
            = dispatch_native(c.n, fp_mask, pc, c.ints.data(), c.fps.data(), &out);
        rd.active_unit.store(nullptr, rlx);
        if (status == V16_STATUS_OK) {
            auto& cnt = meta->native_stripes[rd.stripe_idx].count;
            if (rd.exclusive_stripe)
                cnt.store(cnt.load(rlx) + 1, rlx);
            else
                cnt.fetch_add(1, rlx);
            return box_native_ret(unpack_sig_slot_ret_rep(key), out.rets[0]);
        }
        if (status == V16_STATUS_BOXED) {
            if (meta->deopt_count.fetch_add(1, rlx) + 1 >= 2) invalidate_fn_meta(meta, true);
            return reinterpret_cast<PyObject*>(uintptr_t(out.rets[0].obj_ref));
        }
        if (status == V16_STATUS_DETACHED) {
            meta->bailout_calls.fetch_add(1, rlx);
            detached = true;
            return nullptr;
        }
        meta->deopt_count.fetch_add(1, rlx);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "native dispatch failed");
        return nullptr;
    }
    return nullptr;
}

}   // namespace

/// Classify and unbox up to 8 positional Python arguments into PrimIR scalar/object slots.
bool classify_and_unbox_args(
    PyObject* const*         args,
    size_t                   n,
    std::span<prim::val_rep> reps,
    std::span<int64_t>       i64,
    std::span<double>        f64
) noexcept {
    if (n > 8 || n > reps.size() || n > i64.size() || n > f64.size()) return false;
    for (size_t i = 0; i < n; ++i) {
        PyObject* a = args[i];
        reps[i]     = prim::val_rep::obj_ref;
        i64[i]      = reinterpret_cast<int64_t>(a);
        if (PyFloat_CheckExact(a)) {
            reps[i] = prim::val_rep::f64;
            f64[i]  = PyFloat_AS_DOUBLE(a);
        } else if (PyBool_Check(a)) {
            reps[i] = prim::val_rep::bool_;
            i64[i]  = (a == Py_True) ? 1 : 0;
        } else if (PyLong_CheckExact(a)) {
            const auto* lo = reinterpret_cast<const PyLongObject*>(a);
            if (PyUnstable_Long_IsCompact(lo)) {
                reps[i] = prim::val_rep::i64;
                i64[i]  = int64_t(PyUnstable_Long_CompactValue(lo));
            } else {
                int             ovf = 0;
                const long long v   = PyLong_AsLongLongAndOverflow(a, &ovf);
                if (ovf == 0 && !(v == -1 && PyErr_Occurred())) {
                    reps[i] = prim::val_rep::i64;
                    i64[i]  = int64_t(v);
                } else {
                    PyErr_Clear();
                }
            }
        }
    }
    return true;
}

/// Pack parameter representation tuple and return representation into a 64-bit signature slot key.
uint64_t pack_sig_slot_key(std::span<const prim::val_rep> reps, prim::val_rep ret) noexcept {
    const auto s = prim::compute_sig_key(reps, uint8_t(ret) | 0x80u);
    return (UINT64_C(1) << 63) | uint64_t(s.arity) | (uint64_t(s.call_flags) << 8)
           | (uint64_t(s.first8_reps) << 16) | (uint64_t(s.overflow_hash) << 48);
}

/// Extract the return representation tag from a packed 64-bit signature slot key.
prim::val_rep unpack_sig_slot_ret_rep(uint64_t key) noexcept {
    return static_cast<prim::val_rep>((key >> 8) & 0x7fu);
}

/// Register the lazy warmup compilation callback invoked on signature cache misses.
void set_warmup_compile_hook(WarmupCompileHook hook) noexcept {
    warmup_compile_hook.store(hook, std::memory_order_release);
}

/// PEP 590 vectorcall entry point dispatching warmed signatures to native PrimIR units.
PyObject* jit_vectorcall_meta(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, FnMeta* meta
) noexcept {
    if (!meta || !meta->stock_vectorcall) {
        PyErr_SetString(PyExc_RuntimeError, "missing JIT function metadata");
        return nullptr;
    }
    auto         fb    = [&]() { return meta->stock_vectorcall(callable, args, nargsf, kwnames); };
    const size_t nargs = PyVectorcall_NARGS(nargsf);
    const bool   allow
        = process_jit_enabled()
          || (meta->verifying.load(std::memory_order_acquire) && process_verification_allowed());
    if (!allow || kwnames || nargs > 4 || meta->demoted.load(std::memory_order_relaxed))
        return fb();

    UnboxedCall c{.n = nargs};
    if (!classify_and_unbox_args(args, nargs, c.reps, c.ints, c.fps)) return fb();
    uint64_t f8 = 0;
    for (size_t i = 0; i < nargs; ++i) f8 |= (uint64_t(c.reps[i]) & 0xFu) << (4u * i);
    c.pfx = (UINT64_C(1) << 63) | uint64_t(nargs) | (UINT64_C(0x80) << 8) | (f8 << 16);

    bool att = false, det = false;
    if (PyObject* r = try_run_slots(meta, c, att, det)) return r;
    if (det) return fb();
    if (att) return nullptr;

    const uint64_t calls = meta->warmup_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    const int32_t  ov    = meta->warmup_override.load(std::memory_order_relaxed);
    auto           hook  = warmup_compile_hook.load(std::memory_order_acquire);
    if (hook && calls >= (ov >= 0 ? uint64_t(ov) : 2u)) {
        (void)hook(meta, {c.reps.data(), nargs});
        if (PyObject* r = try_run_slots(meta, c, att, det)) return r;
        if (det) return fb();
        if (att) return nullptr;
    }
    return fb();
}

/// Fallback vectorcall trampoline resolving FnMeta via registry lookup when no RX stub is bound.
PyObject* py_vectorcall_trampoline(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames
) noexcept {
    FnMeta* m = lookup_fn_meta(reinterpret_cast<PyFunctionObject*>(callable));
    return m ? jit_vectorcall_meta(callable, args, nargsf, kwnames, m) :
               PyObject_Vectorcall(callable, args, nargsf, kwnames);
}

}   // namespace v16::py
