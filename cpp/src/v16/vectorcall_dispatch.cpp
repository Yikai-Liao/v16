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

/// Compute the packed lookup key for one parameter and return signature.
uint64_t key_for(std::span<const prim::val_rep> reps, prim::val_rep ret) noexcept {
    const auto sig    = prim::compute_sig_key(reps, static_cast<uint8_t>(ret) | 0x80u);
    uint64_t   packed = UINT64_C(1) << 63;
    packed |= static_cast<uint64_t>(sig.arity);
    packed |= static_cast<uint64_t>(sig.call_flags) << 8;
    packed |= static_cast<uint64_t>(sig.first8_reps) << 16;
    packed |= static_cast<uint64_t>(sig.overflow_hash) << 48;
    return packed;
}


/// Select one argument from its typed storage without converting integers through floating point.
template<size_t Mask, size_t I>
auto pick_arg(const int64_t* ints, const double* fps) noexcept {
    if constexpr (((Mask >> I) & 1u) != 0u)
        return fps[I];
    else
        return ints[I];
}

/// Invoke a native primitive entry point with arguments selected by its floating-point mask.
template<size_t Arity, size_t Mask, size_t... I>
uint32_t invoke_impl(
    void*                pc,
    const int64_t*       ints,
    const double*        fps,
    prim::prim_call_out* out,
    std::index_sequence<I...>
) noexcept {
    using Fn = uint32_t (*)(
        std::conditional_t<((Mask >> I) & 1u) != 0u, double, int64_t>..., prim::prim_call_out*
    );
    return reinterpret_cast<Fn>(pc)(pick_arg<Mask, I>(ints, fps)..., out);
}

/// Invoke one arity/mask specialization using the primitive status-out ABI.
template<size_t Arity, size_t Mask>
uint32_t invoke_prim_status_out(
    void* pc, const int64_t* ints, const double* fps, prim::prim_call_out* out
) noexcept {
    return invoke_impl<Arity, Mask>(pc, ints, fps, out, std::make_index_sequence<Arity>{});
}

/// Dispatch to the compile-time mask specialization matching the runtime mask.
template<size_t Arity, size_t... Masks>
uint32_t select_mask(
    size_t               mask,
    void*                pc,
    const int64_t*       ints,
    const double*        fps,
    prim::prim_call_out* out,
    std::index_sequence<Masks...>
) noexcept {
    uint32_t   result = V16_STATUS_EXC;
    const bool found
        = ((mask == Masks ?
                (result = invoke_prim_status_out<Arity, Masks>(pc, ints, fps, out), true) :
                false)
           || ...);
    return found ? result : V16_STATUS_EXC;
}

/// Dispatch a native primitive entry point for supported arities.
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
    case 5: return select_mask<5>(mask, pc, ints, fps, out, std::make_index_sequence<32>{});
    case 6: return select_mask<6>(mask, pc, ints, fps, out, std::make_index_sequence<64>{});
    case 7: return select_mask<7>(mask, pc, ints, fps, out, std::make_index_sequence<128>{});
    case 8: return select_mask<8>(mask, pc, ints, fps, out, std::make_index_sequence<256>{});
    default: return V16_STATUS_EXC;
    }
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
        if (PyFloat_CheckExact(args[n])) {
            reps[n] = prim::val_rep::f64;
            f64[n]  = PyFloat_AS_DOUBLE(args[n]);
        } else if (PyBool_Check(args[n])) {
            reps[n] = prim::val_rep::bool_;
            i64[n]  = args[n] == Py_True ? 1 : 0;
        } else if (PyLong_CheckExact(args[n])) {
            const auto* long_obj = reinterpret_cast<const PyLongObject*>(args[n]);
            if (PyUnstable_Long_IsCompact(long_obj)) {
                reps[n] = prim::val_rep::i64;
                i64[n]  = static_cast<int64_t>(PyUnstable_Long_CompactValue(long_obj));
                continue;
            }
            int             overflow = 0;
            const long long value    = PyLong_AsLongLongAndOverflow(args[n], &overflow);
            if (overflow == 0 && !(value == -1 && PyErr_Occurred())) {
                reps[n] = prim::val_rep::i64;
                i64[n]  = static_cast<int64_t>(value);
            } else {
                PyErr_Clear();
                reps[n] = prim::val_rep::obj_ref;
                i64[n]  = reinterpret_cast<int64_t>(args[n]);
            }
        } else {
            reps[n] = prim::val_rep::obj_ref;
            i64[n]  = reinterpret_cast<int64_t>(args[n]);
        }
    }
    return true;
}

/// Pack the parameter and return representations into a SigSlot key.
uint64_t pack_sig_slot_key(std::span<const prim::val_rep> reps, prim::val_rep ret) noexcept {
    return key_for(reps, ret);
}

/// Extract the return representation encoded in a SigSlot key.
prim::val_rep unpack_sig_slot_ret_rep(uint64_t key) noexcept {
    return static_cast<prim::val_rep>((key >> 8) & 0x7fu);
}

/// Configure the optional warmup compiler callback.
void set_warmup_compile_hook(WarmupCompileHook hook) noexcept {
    warmup_compile_hook.store(hook, std::memory_order_release);
}

/// Invoke the metadata-specialized vectorcall implementation.
PyObject* jit_vectorcall_meta(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames, FnMeta* meta
) noexcept {
    if (meta == nullptr || meta->stock_vectorcall == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "missing JIT function metadata");
        return nullptr;
    }
    const size_t nargs = PyVectorcall_NARGS(nargsf);
    auto fallback      = [&]() { return meta->stock_vectorcall(callable, args, nargsf, kwnames); };
    if (kwnames != nullptr || nargs > 8 || meta->demoted.load(std::memory_order_relaxed))
        return fallback();

    std::array<prim::val_rep, 8> reps{};
    std::array<int64_t, 8>       ints{};
    std::array<double, 8>        fps{};
    if (!classify_and_unbox_args(args, nargs, reps, ints, fps)) return fallback();
    uint64_t first8 = 0;
    for (size_t i = 0; i < nargs; ++i)
        first8 |= (static_cast<uint64_t>(reps[i]) & 0xFu) << (4u * i);
    constexpr uint64_t RET_MASK          = UINT64_C(0x7f) << 8;
    const uint64_t     comparable_prefix = (UINT64_C(1) << 63) | static_cast<uint64_t>(nargs)
                                           | (UINT64_C(0x80) << 8) | (first8 << 16);

    bool native_attempted = false;
    auto try_dispatch     = [&]() -> PyObject* {
        for (SigSlot& sig_slot : meta->sig_table) {
            const uint64_t key = sig_slot.key_bits.load(std::memory_order_acquire);
            if (key == 0 || (key & ~RET_MASK) != comparable_prefix) continue;
            const prim::val_rep ret  = unpack_sig_slot_ret_rep(key);
            auto*               unit = sig_slot.unit.load(std::memory_order_acquire);
            if (unit == nullptr) continue;
            ThreadCallSlot& reader = current_thread_call_slot();
            if (membarrier_fast_path_enabled()) {
                reader.active_unit.store(unit, std::memory_order_relaxed);
                std::atomic_signal_fence(std::memory_order_seq_cst);
            } else {
                reader.active_unit.store(unit, std::memory_order_seq_cst);
            }
            if (sig_slot.unit.load(std::memory_order_acquire) != unit
                || unit->detached.load(std::memory_order_acquire) != 0) {
                reader.active_unit.store(nullptr, std::memory_order_relaxed);
                continue;
            }
            void* pc = reinterpret_cast<void*>(
                static_cast<uintptr_t>(sig_slot.entry_pc.load(std::memory_order_acquire))
            );
            if (pc == nullptr) pc = unit->entry_ptrs[0];
            if (pc == nullptr) {
                reader.active_unit.store(nullptr, std::memory_order_relaxed);
                continue;
            }
            size_t fp_mask = 0;
            for (size_t i = 0; i < nargs; ++i)
                if (prim::is_fp_rep(reps[i])) fp_mask |= size_t{1} << i;
            prim::prim_call_out out{};
            native_attempted = true;
            const uint32_t status
                = dispatch_native(nargs, fp_mask, pc, ints.data(), fps.data(), &out);
            reader.active_unit.store(nullptr, std::memory_order_relaxed);
            switch (status) {
            case V16_STATUS_OK: {
                auto& counter = meta->native_stripes[reader.stripe_idx].count;
                if (reader.exclusive_stripe) {
                    counter.store(
                        counter.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed
                    );
                } else {
                    counter.fetch_add(1, std::memory_order_relaxed);
                }
                if (ret == prim::val_rep::i64)
                    return reinterpret_cast<PyObject*>(
                        static_cast<uintptr_t>(py_box_i64(out.rets[0].i64))
                    );
                if (ret == prim::val_rep::f64)
                    return reinterpret_cast<PyObject*>(
                        static_cast<uintptr_t>(py_box_f64(out.rets[0].f64))
                    );
                if (ret == prim::val_rep::bool_)
                    return Py_NewRef(out.rets[0].u64 ? Py_True : Py_False);
                if (ret == prim::val_rep::obj_ref)
                    return reinterpret_cast<PyObject*>(out.rets[0].obj_ref);
                PyErr_SetString(PyExc_RuntimeError, "unsupported native return representation");
                return nullptr;
            }
            case V16_STATUS_BOXED:
                if (meta->deopt_count.fetch_add(1, std::memory_order_relaxed) + 1 >= 2)
                    invalidate_fn_meta(meta, /*demote=*/true);
                return reinterpret_cast<PyObject*>(static_cast<uintptr_t>(out.rets[0].obj_ref));
            case V16_STATUS_DETACHED:
                meta->bailout_calls.fetch_add(1, std::memory_order_relaxed);
                return fallback();
            case V16_STATUS_EXC:
                meta->deopt_count.fetch_add(1, std::memory_order_relaxed);
                if (!PyErr_Occurred())
                    PyErr_SetString(PyExc_RuntimeError, "native dispatch failed");
                return nullptr;
            default:
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "invalid native status");
                return nullptr;
            }
        }
        return nullptr;
    };

    if (PyObject* native_result = try_dispatch()) return native_result;
    if (native_attempted) return nullptr;
    const uint64_t calls     = meta->warmup_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    const int32_t  override  = meta->warmup_override.load(std::memory_order_relaxed);
    const uint64_t threshold = override >= 0 ? static_cast<uint64_t>(override) : 2u;
    auto           hook      = warmup_compile_hook.load(std::memory_order_acquire);
    if (hook != nullptr && calls >= threshold) {
        (void)hook(meta, std::span<const prim::val_rep>(reps.data(), nargs));
        if (PyObject* native_result = try_dispatch()) return native_result;
        if (native_attempted) return nullptr;
    }
    return fallback();
}

/// Lock-free PEP 590 vectorcall trampoline for legacy direct callers.
PyObject* py_vectorcall_trampoline(
    PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames
) noexcept {
    auto*   fn   = reinterpret_cast<PyFunctionObject*>(callable);
    FnMeta* meta = lookup_fn_meta(fn);
    return meta == nullptr ? PyObject_Vectorcall(callable, args, nargsf, kwnames) :
                             jit_vectorcall_meta(callable, args, nargsf, kwnames, meta);
}
}   // namespace v16::py
