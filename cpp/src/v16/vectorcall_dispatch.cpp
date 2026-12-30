// SPDX-License-Identifier: MIT
#include "vectorcall_dispatch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "runtime/island.hpp"
#include "runtime_bridge.hpp"
#include "substrate/abi.hpp"
#include "substrate/prim/lower.hpp"

namespace v16::py {
namespace {

using R = prim::val_rep;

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

template<size_t A, size_t M = 0, size_t K = 0>
uint32_t dispatch_mask(
    size_t mask, void* pc, const int64_t* iv, const double* fv, prim::prim_call_out* o
) noexcept {
    if constexpr (K == 0) {
        if (mask == 0) return invoke_mask<0>(pc, iv, fv, o, std::make_index_sequence<A>{});
        if (mask == (size_t{1} << A) - 1)
            return invoke_mask<(size_t{1} << A) - 1>(pc, iv, fv, o, std::make_index_sequence<A>{});
        if constexpr (A > 4) return V16_STATUS_EXC;
    }
    if constexpr (K < A && K < 4)
        return mask & (size_t{1} << K) ?
                   dispatch_mask<A, M | (size_t{1} << K), K + 1>(mask, pc, iv, fv, o) :
                   dispatch_mask<A, M, K + 1>(mask, pc, iv, fv, o);
    else
        return invoke_mask<M>(pc, iv, fv, o, std::make_index_sequence<A>{});
}

uint32_t dispatch_native(
    size_t arity, size_t mask, void* pc, const int64_t* iv, const double* fv, prim::prim_call_out* o
) noexcept {
    switch (arity) {
    case 0: return dispatch_mask<0>(mask, pc, iv, fv, o);
    case 1: return dispatch_mask<1>(mask, pc, iv, fv, o);
    case 2: return dispatch_mask<2>(mask, pc, iv, fv, o);
    case 3: return dispatch_mask<3>(mask, pc, iv, fv, o);
    case 4: return dispatch_mask<4>(mask, pc, iv, fv, o);
    case 5: return dispatch_mask<5>(mask, pc, iv, fv, o);
    case 6: return dispatch_mask<6>(mask, pc, iv, fv, o);
    case 7: return dispatch_mask<7>(mask, pc, iv, fv, o);
    case 8: return dispatch_mask<8>(mask, pc, iv, fv, o);
    case 9: return dispatch_mask<9>(mask, pc, iv, fv, o);
    case 10: return dispatch_mask<10>(mask, pc, iv, fv, o);
    case 11: return dispatch_mask<11>(mask, pc, iv, fv, o);
    case 12: return dispatch_mask<12>(mask, pc, iv, fv, o);
    case 13: return dispatch_mask<13>(mask, pc, iv, fv, o);
    case 14: return dispatch_mask<14>(mask, pc, iv, fv, o);
    case 15: return dispatch_mask<15>(mask, pc, iv, fv, o);
    default: return V16_STATUS_EXC;
    }
}

PyObject* box_native_ret(R ret, prim::val_slot s) noexcept {
    if (ret == R::i64) return PyLong_FromLongLong(s.i64);
    if (ret == R::f64) return PyFloat_FromDouble(s.f64);
    if (ret == R::bool_) return Py_NewRef(s.u64 ? Py_True : Py_False);
    if (ret == R::obj_ref) return reinterpret_cast<PyObject*>(uintptr_t(s.obj_ref));
    PyErr_SetString(PyExc_RuntimeError, "unsupported native return representation");
    return nullptr;
}

PyObject* box_native_result(
    uint8_t ret_arity, const R* ret_reps, const prim::prim_call_out& out
) noexcept {
    if (ret_arity <= 1u) return box_native_ret(ret_reps[0], out.rets[0]);
    PyObject* tuple = PyTuple_New(Py_ssize_t(ret_arity));
    if (!tuple) return nullptr;
    for (size_t i = 0; i < ret_arity; ++i) {
        PyObject* item = box_native_ret(ret_reps[i], out.rets[i]);
        if (!item) {
            Py_DECREF(tuple);
            return nullptr;
        }
        PyTuple_SET_ITEM(tuple, Py_ssize_t(i), item);
    }
    return tuple;
}

bool unbox_exact_i64(PyObject* arg, int64_t& value) noexcept {
    if (!PyLong_CheckExact(arg)) return false;
    const auto* lo  = reinterpret_cast<const PyLongObject*>(arg);
    int         ovf = 0;
    const auto  v   = PyUnstable_Long_IsCompact(lo) ? PyUnstable_Long_CompactValue(lo) :
                                                      PyLong_AsLongLongAndOverflow(arg, &ovf);
    if (ovf || PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    value = static_cast<int64_t>(v);
    return true;
}

bool unbox_object_ref(PyObject* arg, int64_t& value) noexcept {
    const PyTypeObject* type = Py_TYPE(arg);
    if (type == &PyFloat_Type || type == &PyBool_Type) return false;
    if (type == &PyLong_Type) {
        int64_t integer = 0;
        if (unbox_exact_i64(arg, integer)) return false;
    }
    value = reinterpret_cast<int64_t>(arg);
    return true;
}

bool unbox_fast_arg(
    PyObject* arg, uint8_t rep, size_t index, int64_t* ints, double* fps, size_t& fp_mask
) noexcept {
    switch (static_cast<R>(rep)) {
    case R::i64: return unbox_exact_i64(arg, ints[index]);
    case R::f64:
        if (!PyFloat_CheckExact(arg)) return false;
        fps[index] = PyFloat_AS_DOUBLE(arg);
        fp_mask |= size_t{1} << index;
        return true;
    case R::bool_:
        if (!PyBool_Check(arg)) return false;
        ints[index] = arg == Py_True ? 1 : 0;
        return true;
    case R::obj_ref: return unbox_object_ref(arg, ints[index]);
    default: return false;
    }
}

struct UnboxedCall {
    size_t                                       n;
    uint64_t                                     pfx;
    size_t                                       fp_mask;
    std::array<R, substrate::kMaxCallArgs>       reps;
    std::array<int64_t, substrate::kMaxCallArgs> ints;
    std::array<double, substrate::kMaxCallArgs>  fps;
};

template<int Arity = -1, int Mask = -1>
[[gnu::always_inline]] inline PyObject* run_sig_slot(
    FnMeta*        meta,
    SigSlot&       slot,
    uint64_t       key,
    size_t         arity,
    size_t         fp_mask,
    const int64_t* ints,
    const double*  fps,
    bool&          attempted,
    bool&          detached,
    const R*       call_reps = nullptr
) noexcept {
    constexpr auto acq = std::memory_order_acquire, rlx = std::memory_order_relaxed;
    auto*          unit = slot.unit.load(acq);
    if (!unit) return nullptr;

    ThreadCallSlot* cached = cached_thread_call_slot();
    ThreadCallSlot& rd     = cached ? *cached : current_thread_call_slot();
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
        return nullptr;
    }

    const auto* ctx = static_cast<const PyDeoptContext*>(unit->reclaim_ctx);
    if constexpr (Arity < 0) {
        // A hashed tail is only a candidate match.
        if ((key & (UINT64_C(1) << 62)) == 0
            && (!ctx || ctx->param_arity != arity
                || !std::equal(call_reps, call_reps + arity, ctx->param_reps.data()))) {
            rd.active_unit.store(nullptr, std::memory_order_release);
            return nullptr;
        }
    }

    prim::prim_call_out out{};
    attempted = true;
    uint32_t status;
    if constexpr (Arity >= 0 && Mask >= 0) {
        status = invoke_mask<size_t(Mask)>(
            pc, ints, fps, &out, std::make_index_sequence<size_t(Arity)>{}
        );
    } else if constexpr (Arity >= 0) {
        status = dispatch_mask<size_t(Arity)>(fp_mask, pc, ints, fps, &out);
    } else {
        status = dispatch_native(arity, fp_mask, pc, ints, fps, &out);
    }
    if (status == V16_STATUS_OK) {
        // The context can be reclaimed as soon as the hazard is cleared.
        const uint8_t          ret_n = ctx ? ctx->ret_arity : 1u;
        const std::array<R, 4> ret_rs
            = ctx ? ctx->ret_reps : std::array<R, 4>{unpack_sig_slot_ret_rep(key)};
        rd.active_unit.store(nullptr, std::memory_order_release);
        auto& cnt = meta->native_stripes[rd.stripe_idx].count;
        if (rd.exclusive_stripe)
            cnt.store(cnt.load(rlx) + 1, rlx);
        else
            cnt.fetch_add(1, rlx);
        return box_native_result(ret_n, ret_rs.data(), out);
    }
    rd.active_unit.store(nullptr, std::memory_order_release);
    if (status == V16_STATUS_BOXED) {
        meta->deopt_exits.fetch_add(1, rlx);
        if (meta->deopt_count.fetch_add(1, rlx) + 1 >= 2) invalidate_fn_meta(meta, true);
        return reinterpret_cast<PyObject*>(uintptr_t(out.rets[0].obj_ref));
    }
    if (status == V16_STATUS_DETACHED) {
        meta->bailout_calls.fetch_add(1, rlx);
        meta->stock_fallbacks.fetch_add(1, rlx);
        detached = true;
        return nullptr;
    }
    meta->deopt_count.fetch_add(1, rlx);
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "native dispatch failed");
    return nullptr;
}

template<size_t... I>
bool unbox_all_i64(PyObject* const* args, int64_t* ints, std::index_sequence<I...>) noexcept {
    return (unbox_exact_i64(args[I], ints[I]) && ...);
}

template<size_t... I>
bool unbox_all_f64(PyObject* const* args, double* fps, std::index_sequence<I...>) noexcept {
    return (
        (PyFloat_CheckExact(args[I]) ? (fps[I] = PyFloat_AS_DOUBLE(args[I]), true) : false) && ...
    );
}

template<size_t A>
PyObject* run_monomorphic_i64(
    FnMeta*          meta,
    SigSlot&         slot,
    uint64_t         key,
    PyObject* const* args,
    bool&            attempted,
    bool&            detached
) noexcept {
    int64_t ints[4];
    double  fps[4];
    if (!unbox_all_i64(args, ints, std::make_index_sequence<A>{})) return nullptr;
    return run_sig_slot<int(A), 0>(meta, slot, key, A, 0, ints, fps, attempted, detached);
}

template<size_t ObjectIndex, size_t... I>
bool unbox_object_i64_args(
    PyObject* const* args, int64_t* ints, std::index_sequence<I...>
) noexcept {
    auto unbox = [&]<size_t Index>() noexcept {
        if constexpr (Index == ObjectIndex)
            return unbox_object_ref(args[Index], ints[Index]);
        else
            return unbox_exact_i64(args[Index], ints[Index]);
    };
    return (unbox.template operator()<I>() && ...);
}

template<size_t A, size_t ObjectIndex>
constexpr uint64_t object_i64_param_bits() noexcept {
    uint64_t bits = 0;
    for (size_t i = 0; i < A; ++i) {
        const R rep = i == ObjectIndex ? R::obj_ref : R::i64;
        bits |= uint64_t(rep) << (i * 4u);
    }
    return bits;
}

template<size_t A, size_t ObjectIndex>
PyObject* run_monomorphic_object_i64(
    FnMeta*          meta,
    SigSlot&         slot,
    uint64_t         key,
    PyObject* const* args,
    bool&            attempted,
    bool&            detached
) noexcept {
    int64_t ints[4];
    double  fps[4];
    if (!unbox_object_i64_args<ObjectIndex>(args, ints, std::make_index_sequence<A>{}))
        return nullptr;
    return run_sig_slot<int(A), 0>(meta, slot, key, A, 0, ints, fps, attempted, detached);
}

template<size_t A>
PyObject* run_monomorphic_f64(
    FnMeta*          meta,
    SigSlot&         slot,
    uint64_t         key,
    PyObject* const* args,
    bool&            attempted,
    bool&            detached
) noexcept {
    int64_t ints[4];
    double  fps[4];
    if (!unbox_all_f64(args, fps, std::make_index_sequence<A>{})) return nullptr;
    constexpr size_t fp_mask = (size_t{1} << A) - 1u;
    return run_sig_slot<int(A), int(fp_mask)>(
        meta, slot, key, A, fp_mask, ints, fps, attempted, detached
    );
}

template<size_t A>
PyObject* run_monomorphic_mixed(
    FnMeta*          meta,
    SigSlot&         slot,
    uint64_t         key,
    PyObject* const* args,
    bool&            attempted,
    bool&            detached
) noexcept {
    int64_t ints[4];
    double  fps[4];
    size_t  fp_mask = 0;
    for (size_t i = 0; i < A; ++i) {
        const auto rep = static_cast<uint8_t>((key >> (16u + i * 4u)) & 0x0fu);
        if (!unbox_fast_arg(args[i], rep, i, ints, fps, fp_mask)) return nullptr;
    }
    if (fp_mask == 0)
        return run_sig_slot<int(A), 0>(meta, slot, key, A, 0, ints, fps, attempted, detached);
    return run_sig_slot<int(A)>(meta, slot, key, A, fp_mask, ints, fps, attempted, detached);
}

PyObject* try_run_monomorphic(
    FnMeta* meta, PyObject* const* args, size_t nargs, bool& attempted, bool& detached
) noexcept {
    if (nargs > 4) return nullptr;
    SigSlot&       slot = meta->sig_table[0];
    const uint64_t key  = slot.key_bits.load(std::memory_order_acquire);
    if ((key & (UINT64_C(1) << 63)) == 0 || (key & UINT64_C(0xff)) != nargs) return nullptr;

    const uint64_t param_bits = (key >> 16) & 0xffffu;
    const uint64_t param_mask = nargs == 4 ? 0xffffu : (UINT64_C(1) << (nargs * 4u)) - 1u;
    const uint64_t i64_bits   = (uint64_t(R::i64) * 0x1111u) & param_mask;
    const uint64_t f64_bits   = (uint64_t(R::f64) * 0x1111u) & param_mask;
    if (param_bits == i64_bits) {
        switch (nargs) {
        case 0: return run_monomorphic_i64<0>(meta, slot, key, args, attempted, detached);
        case 1: return run_monomorphic_i64<1>(meta, slot, key, args, attempted, detached);
        case 2: return run_monomorphic_i64<2>(meta, slot, key, args, attempted, detached);
        case 3: return run_monomorphic_i64<3>(meta, slot, key, args, attempted, detached);
        case 4: return run_monomorphic_i64<4>(meta, slot, key, args, attempted, detached);
        }
    } else if (nargs != 0 && param_bits == f64_bits) {
        switch (nargs) {
        case 1: return run_monomorphic_f64<1>(meta, slot, key, args, attempted, detached);
        case 2: return run_monomorphic_f64<2>(meta, slot, key, args, attempted, detached);
        case 3: return run_monomorphic_f64<3>(meta, slot, key, args, attempted, detached);
        case 4: return run_monomorphic_f64<4>(meta, slot, key, args, attempted, detached);
        }
    }

    switch (nargs) {
    case 0: return run_monomorphic_mixed<0>(meta, slot, key, args, attempted, detached);
    case 1:
        if (param_bits == object_i64_param_bits<1, 0>())
            return run_monomorphic_object_i64<1, 0>(meta, slot, key, args, attempted, detached);
        return run_monomorphic_mixed<1>(meta, slot, key, args, attempted, detached);
    case 2:
        if (param_bits == object_i64_param_bits<2, 0>())
            return run_monomorphic_object_i64<2, 0>(meta, slot, key, args, attempted, detached);
        if (param_bits == object_i64_param_bits<2, 1>())
            return run_monomorphic_object_i64<2, 1>(meta, slot, key, args, attempted, detached);
        return run_monomorphic_mixed<2>(meta, slot, key, args, attempted, detached);
    case 3:
        if (param_bits == object_i64_param_bits<3, 0>())
            return run_monomorphic_object_i64<3, 0>(meta, slot, key, args, attempted, detached);
        if (param_bits == object_i64_param_bits<3, 1>())
            return run_monomorphic_object_i64<3, 1>(meta, slot, key, args, attempted, detached);
        if (param_bits == object_i64_param_bits<3, 2>())
            return run_monomorphic_object_i64<3, 2>(meta, slot, key, args, attempted, detached);
        return run_monomorphic_mixed<3>(meta, slot, key, args, attempted, detached);
    case 4:
        if (param_bits == object_i64_param_bits<4, 0>())
            return run_monomorphic_object_i64<4, 0>(meta, slot, key, args, attempted, detached);
        if (param_bits == object_i64_param_bits<4, 1>())
            return run_monomorphic_object_i64<4, 1>(meta, slot, key, args, attempted, detached);
        if (param_bits == object_i64_param_bits<4, 2>())
            return run_monomorphic_object_i64<4, 2>(meta, slot, key, args, attempted, detached);
        if (param_bits == object_i64_param_bits<4, 3>())
            return run_monomorphic_object_i64<4, 3>(meta, slot, key, args, attempted, detached);
        return run_monomorphic_mixed<4>(meta, slot, key, args, attempted, detached);
    default: return nullptr;
    }
}

PyObject* try_run_slots(
    FnMeta* meta, const UnboxedCall& c, bool& attempted, bool& detached
) noexcept {
    constexpr uint64_t kRetMask = UINT64_C(0x7f) << 8;
    constexpr auto     acq      = std::memory_order_acquire;
    const size_t fp_mask = c.fp_mask;

    for (SigSlot& slot : meta->sig_table) {
        const uint64_t key = slot.key_bits.load(acq);
        if (key == 0 || (key & ~kRetMask) != c.pfx) continue;
        if (PyObject* result = run_sig_slot(
                meta,
                slot,
                key,
                c.n,
                fp_mask,
                c.ints.data(),
                c.fps.data(),
                attempted,
                detached,
                c.reps.data()
            ))
            return result;
        if (attempted || detached) return nullptr;
    }
    return nullptr;
}

[[gnu::noinline]] PyObject* jit_vectorcall_slow_path(
    PyObject*        callable,
    PyObject* const* args,
    size_t           nargsf,
    PyObject*        kwnames,
    FnMeta*          meta,
    size_t           nargs
) noexcept {
    auto fallback = [&]() { return meta->stock_vectorcall(callable, args, nargsf, kwnames); };
    auto stock_fb = [&]() {
        meta->stock_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return fallback();
    };
    bool attempted = false;
    bool detached  = false;

    UnboxedCall call;
    call.n = nargs;
    if (!classify_and_unbox_args(
            args, nargs, call.reps, call.ints, call.fps, &call.fp_mask
        ))
        return stock_fb();
    if (nargs > 4 && call.fp_mask != 0 && call.fp_mask != (size_t{1} << nargs) - 1)
        return stock_fb();
    call.pfx = pack_sig_slot_key({call.reps.data(), nargs}, R::void_);

    if (PyObject* result = try_run_slots(meta, call, attempted, detached)) return result;
    if (detached) return fallback();
    if (attempted) return nullptr;

    const uint64_t calls    = meta->warmup_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    const int32_t  override = meta->warmup_override.load(std::memory_order_relaxed);
    auto           hook     = warmup_compile_hook.load(std::memory_order_acquire);
    if (hook && calls >= (override >= 0 ? uint64_t(override) : 2u)) {
        (void)hook(meta, {call.reps.data(), nargs});
        if (PyObject* result = try_run_slots(meta, call, attempted, detached)) return result;
        if (detached) return fallback();
        if (attempted) return nullptr;
        return stock_fb();
    }
    return fallback();
}

}   // namespace

/// Classify positional Python arguments into PrimIR scalar/object slots.
bool classify_and_unbox_args(
    PyObject* const*   args,
    size_t             n,
    std::span<R>       reps,
    std::span<int64_t> i64,
    std::span<double>  f64,
    size_t*            fp_mask_out
) noexcept {
    if (n >= substrate::kMaxCallArgs || n > reps.size() || n > i64.size() || n > f64.size())
        return false;
    size_t fp_mask = 0;
    for (size_t i = 0; i < n; ++i) {
        PyObject* a = args[i];
        reps[i]     = R::obj_ref;
        i64[i]      = reinterpret_cast<int64_t>(a);
        if (PyFloat_CheckExact(a)) {
            reps[i] = R::f64;
            f64[i]  = PyFloat_AS_DOUBLE(a);
            fp_mask |= size_t{1} << i;
        } else if (PyBool_Check(a)) {
            reps[i] = R::bool_;
            i64[i]  = (a == Py_True) ? 1 : 0;
        } else if (PyLong_CheckExact(a)) {
            const auto* lo  = reinterpret_cast<const PyLongObject*>(a);
            int         ovf = 0;
            const auto  v   = PyUnstable_Long_IsCompact(lo) ? PyUnstable_Long_CompactValue(lo) :
                                                              PyLong_AsLongLongAndOverflow(a, &ovf);
            if (ovf || PyErr_Occurred()) {
                PyErr_Clear();
                continue;
            }
            reps[i] = R::i64;
            i64[i]  = int64_t(v);
        }
    }
    if (fp_mask_out) *fp_mask_out = fp_mask;
    return true;
}

static_assert(
    substrate::kMaxCallArgs <= 16, "pack_sig_slot_key exact tail encodes indices 8..14 in 14 bits"
);

/// Pack parameter representation tuple and return representation into a 64-bit signature slot key.
uint64_t pack_sig_slot_key(std::span<const R> reps, R ret) noexcept {
    uint64_t hi    = 0;
    bool     exact = reps.size() < substrate::kMaxCallArgs;
    for (size_t i = 8; exact && i < reps.size(); ++i) {
        uint64_t tag = 0;
        if (reps[i] == R::i64)
            tag = 0;
        else if (reps[i] == R::f64)
            tag = 1;
        else if (reps[i] == R::bool_)
            tag = 2;
        else if (reps[i] == R::obj_ref)
            tag = 3;
        else
            exact = false;
        hi |= tag << ((i - 8u) * 2u);
    }
    const auto     s = prim::compute_sig_key(reps, uint8_t(ret) | 0x80u);
    const uint64_t tail
        = exact ? ((UINT64_C(1) << 14) | hi) : (uint64_t(s.overflow_hash) & 0x3fffu);
    return (UINT64_C(1) << 63) | uint64_t(s.arity) | (uint64_t(s.call_flags) << 8)
           | (uint64_t(s.first8_reps) << 16) | (tail << 48);
}

/// Extract the return representation tag from a packed 64-bit signature slot key.
R unpack_sig_slot_ret_rep(uint64_t key) noexcept { return static_cast<R>((key >> 8) & 0x7fu); }

/// Register the lazy warmup compilation callback invoked on signature cache misses.
void set_warmup_compile_hook(WarmupCompileHook hook) noexcept {
    warmup_compile_hook.store(hook, std::memory_order_release);
}

/// PEP 590 vectorcall entry point dispatching warmed signatures to native PrimIR units.
PyObject* jit_vectorcall_meta(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, FnMeta* meta
) noexcept {
    // Guard against stale EntryStub invocation after FnMeta slot recycling (ABA).
    if (reinterpret_cast<PyFunctionObject*>(callable) != meta->fn.load(std::memory_order_acquire))
        return PyObject_Vectorcall(callable, args, nargsf, kwnames);
    // Stub and trampoline publication guarantees initialized metadata.
    const size_t nargs = PyVectorcall_NARGS(nargsf);
    const bool   allow
        = process_jit_enabled()
          || (meta->verifying.load(std::memory_order_acquire) && process_verification_allowed());
    if (!allow) return meta->stock_vectorcall(callable, args, nargsf, kwnames);
    if (kwnames || nargs >= substrate::kMaxCallArgs
        || meta->demoted.load(std::memory_order_relaxed)) {
        meta->stock_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return meta->stock_vectorcall(callable, args, nargsf, kwnames);
    }

    bool attempted = false;
    bool detached  = false;
    island::sync_clean_eval_breaker();
    if (PyObject* result = try_run_monomorphic(meta, args, nargs, attempted, detached))
        return result;
    if (detached) return meta->stock_vectorcall(callable, args, nargsf, kwnames);
    if (attempted) return nullptr;

    return jit_vectorcall_slow_path(callable, args, nargsf, kwnames, meta, nargs);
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
