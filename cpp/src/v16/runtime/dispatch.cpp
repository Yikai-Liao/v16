// SPDX-License-Identifier: MIT
#include "runtime/dispatch.hpp"

#include <algorithm>
#include <cstring>
#include <opcode.h>
#include <utility>

#include "lift/py315.hpp"
#include "runtime/deopt_bridge.hpp"
#include "runtime/island.hpp"

namespace v16::py {
namespace {

struct CompileLatchGuard {
    FnMeta* m   = nullptr;
    bool    won = false;
    explicit CompileLatchGuard(FnMeta* meta) noexcept : m(meta) {
        bool exp = false;
        won = m->compiling.compare_exchange_strong(exp, true, std::memory_order_acq_rel);
    }
    ~CompileLatchGuard() noexcept {
        if (won && m != nullptr) m->compiling.store(false, std::memory_order_release);
    }
};

/// Invoke an integer-only compiled unit of compile-time arity sizeof...(Is).
template <size_t... Is>
uint32_t call_gpr_arity(void* fn_ptr, const uint64_t* a, prim::prim_call_out* out,
                        std::index_sequence<Is...>) noexcept {
    using FnT = uint32_t (*)(decltype((void(Is), uint64_t{}))..., prim::prim_call_out*);
    return reinterpret_cast<FnT>(fn_ptr)(a[Is]..., out);
}

/// Dispatch a 4-status native unit across mixed GPR/FPR System V / AAPCS64 registers.
uint32_t invoke_status_out_unit(const substrate::compiled_unit* u, const UnitRuntimeData* ud,
                                const prim::val_slot* arg_slots,
                                prim::prim_call_out* out) noexcept {
    void* fn_ptr = u->entry_ptrs[0];
    const uint8_t n = ud->arg_count;
    if (n <= 5u) {
        uint64_t g[6]{};
        double   f[5]{};
        uint8_t  gi = 0u, fi = 0u;
        for (uint8_t i = 0; i < n; ++i) {
            if (prim::is_fp_rep(ud->arg_reps[i])) f[fi++] = arg_slots[i].f64;
            else                                  g[gi++] = arg_slots[i].u64;
        }
        g[gi++] = reinterpret_cast<uint64_t>(out);
        using MixedFn = uint32_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                     uint64_t, double, double, double, double, double);
        return reinterpret_cast<MixedFn>(fn_ptr)(
            g[0], g[1], g[2], g[3], g[4], g[5], f[0], f[1], f[2], f[3], f[4]);
    }
    uint64_t a[15]{};
    for (uint8_t i = 0; i < n && i < 15u; ++i) a[i] = arg_slots[i].u64;
    static constexpr uint32_t (*CALLERS[10])(void*, const uint64_t*, prim::prim_call_out*) = {
        [](void* p, const uint64_t* x, prim::prim_call_out* o) {
            return call_gpr_arity(p, x, o, std::make_index_sequence<6>{}); },
        [](void* p, const uint64_t* x, prim::prim_call_out* o) {
            return call_gpr_arity(p, x, o, std::make_index_sequence<7>{}); },
        [](void* p, const uint64_t* x, prim::prim_call_out* o) {
            return call_gpr_arity(p, x, o, std::make_index_sequence<8>{}); },
        [](void* p, const uint64_t* x, prim::prim_call_out* o) {
            return call_gpr_arity(p, x, o, std::make_index_sequence<9>{}); },
        [](void* p, const uint64_t* x, prim::prim_call_out* o) {
            return call_gpr_arity(p, x, o, std::make_index_sequence<10>{}); },
        [](void* p, const uint64_t* x, prim::prim_call_out* o) {
            return call_gpr_arity(p, x, o, std::make_index_sequence<11>{}); },
        [](void* p, const uint64_t* x, prim::prim_call_out* o) {
            return call_gpr_arity(p, x, o, std::make_index_sequence<12>{}); },
        [](void* p, const uint64_t* x, prim::prim_call_out* o) {
            return call_gpr_arity(p, x, o, std::make_index_sequence<13>{}); },
        [](void* p, const uint64_t* x, prim::prim_call_out* o) {
            return call_gpr_arity(p, x, o, std::make_index_sequence<14>{}); },
        [](void* p, const uint64_t* x, prim::prim_call_out* o) {
            return call_gpr_arity(p, x, o, std::make_index_sequence<15>{}); },
    };
    return CALLERS[std::min<uint8_t>(n, 15u) - 6u](fn_ptr, a, out);
}

/// Encode argument representations and optional buffer/bool specialization salt into sig_key.
prim::sig_key sig_key_from_reps(const prim::val_rep* reps, uint8_t arity,
                                bool specialized, uint16_t extra_hash = 0u) noexcept {
    prim::sig_key key{};
    key.arity      = arity;
    key.call_flags = specialized ? 1u : 0u;
    for (uint8_t i = 0; i < std::min<uint8_t>(arity, 8u); ++i)
        key.first8_reps |= (static_cast<uint32_t>(reps[i]) & 0xFu) << (i * 4u);
    uint16_t h = extra_hash;
    for (uint8_t i = 8u; i < arity; ++i)
        h = static_cast<uint16_t>(((h ? h : 0x811Cu) ^ static_cast<uint8_t>(reps[i])) * 0x0101u);
    key.overflow_hash = h;
    return key;
}

/// Resolve positional call arguments, filling trailing defaults from fn->func_defaults.
PyObject* const* resolve_pos_args(PyFunctionObject* fn, PyCodeObject* co, PyObject* const* args,
                                  Py_ssize_t nargs, PyObject** scratch,
                                  Py_ssize_t& out_n) noexcept {
    if ((co->co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR |
                         CO_VARARGS | CO_VARKEYWORDS)) != 0 ||
        co->co_kwonlyargcount > 0 || co->co_argcount > 15 || nargs > co->co_argcount) {
        return nullptr;
    }
    if (nargs == co->co_argcount) return out_n = nargs, args;
    PyObject* defs = fn->func_defaults;
    if (defs == nullptr || !PyTuple_Check(defs)) return nullptr;
    const Py_ssize_t nd = PyTuple_GET_SIZE(defs);
    const Py_ssize_t req_pos = co->co_argcount - nd;
    if (nargs < req_pos) return nullptr;
    for (Py_ssize_t i = 0; i < nargs; ++i) scratch[i] = args[i];
    for (Py_ssize_t i = nargs; i < co->co_argcount; ++i)
        scratch[i] = PyTuple_GET_ITEM(defs, i - req_pos);
    return out_n = co->co_argcount, scratch;
}

/// Return true if co contains any backward bytecode jump (loop backedge).
bool code_has_loop(PyCodeObject* co) noexcept {
    Py_ssize_t len = 0;
    const uint16_t* u = island::direct_code_units(co, len);
    PyObject* own = nullptr;
    if (u == nullptr) {
        own = PyCode_GetCode(co);
        if (own == nullptr || !PyBytes_Check(own)) return PyErr_Clear(), false;
        len = PyBytes_GET_SIZE(own) / 2;
        u = reinterpret_cast<const uint16_t*>(PyBytes_AS_STRING(own));
    }
    bool loop = false;
    for (Py_ssize_t i = 0; i < len;) {
        const uint8_t rop = island::deinstrument_opcode(static_cast<uint8_t>(u[i] & 0xFFu));
        const uint8_t bop = island::base_opcode(rop);
        if (bop == JUMP_BACKWARD || bop == JUMP_BACKWARD_NO_INTERRUPT || bop == FOR_ITER) {
            loop = true;
            break;
        }
        i += 1 + (own == nullptr ? island::inline_cache_units(rop) : 0);
    }
    Py_XDECREF(own);
    return loop;
}

/// Return the 1-based call count on which fn transitions from interpreter warmup to native JIT.
uint64_t effective_warmup(PyFunctionObject* fn, FnMeta* meta) noexcept {
    const int8_t th = meta->fn_type_hints.load(std::memory_order_relaxed);
    const bool use_th = ((th >= 0) ? (th != 0) : global_type_hints_enabled()) &&
                        !meta->distrust_hints.load(std::memory_order_relaxed);
    const bool has_loop = code_has_loop(reinterpret_cast<PyCodeObject*>(fn->func_code));
    if (has_loop && use_th && (fn->func_annotations != nullptr || fn->func_annotate != nullptr))
        return 1ULL;
    const int64_t fw = meta->fn_warmup.load(std::memory_order_relaxed);
    if (fw >= 0) return fw > 0 ? static_cast<uint64_t>(fw) : 1ULL;
    return has_loop ? 2ULL : (global_warmup_threshold() + 1ULL);
}

/// Verify whether a pinned unit's parameter representations accept eff_args.
bool unit_accepts_args(const UnitRuntimeData* ud, PyObject* const* eff_args,
                       Py_ssize_t eff_nargs) noexcept {
    if (ud == nullptr || ud->arg_count != eff_nargs) return false;
    prim::val_slot dmy{};
    for (uint8_t i = 0; i < ud->arg_count; ++i) {
        if (!try_unbox_to_slot(eff_args[i], ud->arg_reps[i], dmy, ud->used_type_hints))
            return false;
        if (((ud->bool_const_mask >> i) & 1u) != 0u) {
            const bool want = ((ud->bool_const_vals >> i) & 1u) != 0u;
            if ((eff_args[i] == Py_True) != want) return false;
        }
    }
    return true;
}

/// Look up and pin a matching slot unit in meta->slots[0..3], tracking 3-strike hint misses.
substrate::compiled_unit* find_pinned_slot_unit(FnMeta* meta, const prim::sig_key& skey,
                                                PyObject* const* eff_args, Py_ssize_t eff_nargs,
                                                bool& slots02_full, bool& hint_strike) noexcept {
    slots02_full = true;
    hint_strike = false;
    bool saw_hint_mismatch = false;
    for (size_t i = 0; i < 3u; ++i) {
        if (!meta->slots[i].occupied.load(std::memory_order_acquire)) {
            slots02_full = false;
            continue;
        }
        if (std::memcmp(&meta->slots[i].key, &skey, sizeof(prim::sig_key)) == 0) {
            if (auto* u = substrate::try_pin_unit(meta->slots[i].unit)) {
                if (unit_accepts_args(static_cast<const UnitRuntimeData*>(u->reclaim_ctx),
                                      eff_args, eff_nargs)) return u;
                substrate::release_unit_pin(u);
            }
        }
    }
    for (size_t i = 0; i < 3u; ++i) {
        if (!meta->slots[i].occupied.load(std::memory_order_acquire)) continue;
        if (auto* u = substrate::try_pin_unit(meta->slots[i].unit)) {
            const auto* ud = static_cast<const UnitRuntimeData*>(u->reclaim_ctx);
            if (ud != nullptr && ud->used_type_hints) {
                if (unit_accepts_args(ud, eff_args, eff_nargs)) return u;
                saw_hint_mismatch = true;
            }
            substrate::release_unit_pin(u);
        }
    }
    if (saw_hint_mismatch) {
        const uint8_t hm = meta->hint_misses.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (hm >= 3u) {
            meta->distrust_hints.store(true, std::memory_order_release);
            detach_all_meta_units(meta);
            slots02_full = false;
        } else {
            hint_strike = true;
            return nullptr;
        }
    }
    return meta->slots[3].occupied.load(std::memory_order_acquire)
        ? substrate::try_pin_unit(meta->slots[3].unit) : nullptr;
}

/// Cleanly detach and release an unpublished compiled unit.
void discard_unpublished_unit(substrate::compiled_unit* u, UnitRuntimeData* raw_ud) noexcept {
    u->on_reclaim  = &on_compiled_unit_reclaim;
    u->reclaim_ctx = raw_ud;
    u->detached.store(1u, std::memory_order_release);
    substrate::release_unit_pin(u);
}

/// Convert a native return slot into an owned PyObject* reference without double-retaining obj_ref.
PyObject* take_native_ret_slot(prim::val_slot s, prim::val_rep rep) noexcept {
    return (rep == prim::val_rep::obj_ref) ? reinterpret_cast<PyObject*>(s.obj_ref)
                                           : box_slot_value(s, rep);
}

PyObject* jit_dispatch_impl(PyFunctionObject* fn, FnMeta* meta, PyObject* callable,
                            PyObject* const* raw_args, size_t nargsf, PyObject* kwnames,
                            bool counted) noexcept;

} // namespace

prim::sig_key compute_call_sig_key(PyObject* const* args, Py_ssize_t nargs,
                                   bool specialize_scalars) noexcept {
    const auto arity = static_cast<uint8_t>(std::clamp<Py_ssize_t>(nargs, 0, 15));
    prim::val_rep reps[16]{};
    uint16_t extra_h = 0u;
    prim::val_slot dummy{};
    for (uint8_t i = 0; i < arity; ++i) {
        reps[i] = prim::val_rep::obj_ref;
        if (!specialize_scalars || args == nullptr || args[i] == nullptr) continue;
        PyObject* a = args[i];
        if (PyBool_Check(a)) {
            reps[i] = prim::val_rep::bool_;
            extra_h = static_cast<uint16_t>(
                (extra_h * 33u) ^ static_cast<uint16_t>((i << 2u) | (a == Py_True ? 2u : 1u)));
        } else if (PyFloat_CheckExact(a)) {
            reps[i] = prim::val_rep::f64;
        } else if (PyLong_CheckExact(a) && try_unbox_to_slot(a, prim::val_rep::i64, dummy)) {
            reps[i] = prim::val_rep::i64;
        } else if (PyMemoryView_Check(a)) {
            if (const Py_buffer* bf = PyMemoryView_GET_BUFFER(a); bf != nullptr && bf->ndim == 1) {
                const uint8_t tag = parse_pep3118_format(bf->format, bf->itemsize);
                const uint8_t stg = (bf->strides && bf->strides[0] != bf->itemsize) ? 16u : 0u;
                extra_h = static_cast<uint16_t>(
                    (extra_h * 33u) ^ static_cast<uint16_t>((i << 5u) | tag | stg));
            }
        }
    }
    return sig_key_from_reps(reps, arity, specialize_scalars, extra_h);
}

PyObject* warmup_vectorcall(PyObject* callable, PyObject* const* args,
                            size_t nargsf, PyObject* kwnames) noexcept {
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    const vectorcallfunc stock = stock_function_vectorcall();
    if (!is_runtime_enabled() || kwnames != nullptr || stock == nullptr)
        return stock ? stock(callable, args, nargsf, kwnames) : nullptr;
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    PyObject* scratch[16]{};
    Py_ssize_t eff_nargs = 0;
    if (!resolve_pos_args(fn, co, args, PyVectorcall_NARGS(nargsf), scratch, eff_nargs) ||
        island::has_active_observation(PyThreadState_GetUnchecked(), co)) {
        return stock(callable, args, nargsf, kwnames);
    }
    FnMeta* meta = get_or_create_fn_meta(fn);
    if (meta == nullptr || meta->demoted.load(std::memory_order_acquire))
        return stock(callable, args, nargsf, kwnames);
    const uint64_t calls = meta->call_count.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (calls < effective_warmup(fn, meta)) return stock(callable, args, nargsf, kwnames);
    fn->vectorcall = &jit_vectorcall;
    return jit_dispatch_impl(fn, meta, callable, args, nargsf, kwnames, true);
}

PyObject* jit_vectorcall(PyObject* callable, PyObject* const* args,
                         size_t nargsf, PyObject* kwnames) noexcept {
    auto* fn = reinterpret_cast<PyFunctionObject*>(callable);
    return jit_dispatch_impl(fn, find_fn_meta(fn), callable, args, nargsf, kwnames, false);
}

namespace {

/// Execute or compile a JIT-managed Python function call.
PyObject* jit_dispatch_impl(PyFunctionObject* fn, FnMeta* meta, PyObject* callable,
                            PyObject* const* raw_args, size_t nargsf, PyObject* kwnames,
                            bool counted) noexcept {
    const vectorcallfunc fallback = (meta != nullptr && meta->interp_vectorcall != nullptr)
        ? meta->interp_vectorcall : stock_function_vectorcall();
    if (meta == nullptr || kwnames != nullptr || runtime_disable_depth() > 0u ||
        meta->demoted.load(std::memory_order_acquire) ||
        (!meta->explicit_jit.load(std::memory_order_relaxed) && !is_runtime_enabled())) {
        return fallback(callable, raw_args, nargsf, kwnames);
    }
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    PyThreadState* ts = PyThreadState_GetUnchecked();
    PyObject* scratch[16]{};
    Py_ssize_t nargs = 0;
    PyObject* const* args = resolve_pos_args(
        fn, co, raw_args, PyVectorcall_NARGS(nargsf), scratch, nargs);
    if (args == nullptr || island::has_active_observation(ts, co))
        return fallback(callable, raw_args, nargsf, kwnames);

    const uint64_t calls = counted
        ? meta->call_count.load(std::memory_order_relaxed)
        : (meta->call_count.fetch_add(1u, std::memory_order_relaxed) + 1u);
    if (calls < effective_warmup(fn, meta)) return fallback(callable, raw_args, nargsf, kwnames);

    const bool use_spec = (nargs <= 5);
    const prim::sig_key skey = compute_call_sig_key(args, nargs, use_spec);
    bool slots02_full = false, hint_strike = false;
    substrate::compiled_unit* unit =
        find_pinned_slot_unit(meta, skey, args, nargs, slots02_full, hint_strike);
    if (hint_strike) {
        record_bailout_call(meta);
        return fallback(callable, raw_args, nargsf, kwnames);
    }
    if (unit == nullptr) {
        CompileLatchGuard latch(meta);
        if (!latch.won) return fallback(callable, raw_args, nargsf, kwnames);
        unit = find_pinned_slot_unit(meta, skey, args, nargs, slots02_full, hint_strike);
        if (hint_strike) {
            record_bailout_call(meta);
            return fallback(callable, raw_args, nargsf, kwnames);
        }
        if (unit == nullptr) {
            if (!consume_compile_fuel()) {
                record_cold_reject(V16_REJECT_EPOCH_THRASH_DEMOTED, co);
                record_bailout_call(meta);
                return fallback(callable, raw_args, nargsf, kwnames);
            }
            const int8_t th = meta->fn_type_hints.load(std::memory_order_relaxed);
            CompileRequest req{};
            req.fn             = fn;
            req.meta           = meta;
            req.sample_args    = args;
            req.nargs          = nargs;
            req.widened_mask   = meta->widened_local_mask.load(std::memory_order_acquire);
            req.use_type_hints = ((th >= 0) ? (th != 0) : global_type_hints_enabled()) &&
                                 !meta->distrust_hints.load(std::memory_order_acquire);
            req.force_generic  = !use_spec || slots02_full;
            req.install_exec   = true;

            CompileOutcome out = compile_py315_function(req);
            if (out.unit == nullptr) {
                record_cold_reject(out.reject != V16_REJECT_NONE
                                       ? out.reject : V16_REJECT_UNSUPPORTED_OPCODE, co);
                meta->demoted.store(true, std::memory_order_release);
                fn->vectorcall = fallback;
                record_bailout_call(meta);
                return fallback(callable, raw_args, nargsf, kwnames);
            }
            UnitRuntimeData* raw_ud = out.ud.release();
            if (!publish_compiled_unit(meta, out.key, out.is_generic, out.unit, raw_ud,
                                       out.dep_epoch)) {
                discard_unpublished_unit(out.unit, raw_ud);
                return fallback(callable, raw_args, nargsf, kwnames);
            }
            unit = find_pinned_slot_unit(meta, skey, args, nargs, slots02_full, hint_strike);
            if (unit == nullptr) {
                if (hint_strike) record_bailout_call(meta);
                return fallback(callable, raw_args, nargsf, kwnames);
            }
        }
    }

    auto* ud = static_cast<UnitRuntimeData*>(unit->reclaim_ctx);
    if (ud->safepoint_trip != 0u && !island::has_active_observation(ts, co) &&
        unit->detached.load(std::memory_order_acquire) == 0u) {
        ud->safepoint_trip = 0u;
    }
    prim::val_slot arg_slots[16]{};
    for (uint8_t i = 0; i < ud->arg_count; ++i) {
        if (!try_unbox_to_slot(args[i], ud->arg_reps[i], arg_slots[i], ud->used_type_hints)) {
            substrate::release_unit_pin(unit);
            return fallback(callable, raw_args, nargsf, kwnames);
        }
    }

    record_active_unit_metrics(ud->metrics, meta->recompile_epoch.load(std::memory_order_relaxed));
    ActiveActivation act(ud, fn);
    for (uint8_t i = 0; i < ud->arg_count; ++i) act.entry_args[i] = args[i];
    prim::prim_call_out call_out{};
    const uint32_t st = invoke_status_out_unit(unit, ud, arg_slots, &call_out);
    PyObject* result = nullptr;
    if (st == V16_STATUS_OK) {
        record_native_call(meta);
        if (ud->returns_none) result = Py_NewRef(Py_None);
        else if (ud->ret_count == 1u) result = take_native_ret_slot(call_out.rets[0], ud->ret_reps[0]);
        else {
            result = PyTuple_New(ud->ret_count);
            for (uint8_t j = 0; result != nullptr && j < ud->ret_count; ++j) {
                PyObject* it = take_native_ret_slot(call_out.rets[j], ud->ret_reps[j]);
                if (it == nullptr) { Py_CLEAR(result); break; }
                PyTuple_SET_ITEM(result, j, it);
            }
        }
    } else if (st == V16_STATUS_DETACHED) {
        substrate::release_unit_pin(unit);
        return fallback(callable, raw_args, nargsf, kwnames);
    } else if (act.deopt_handled) {
        result = std::exchange(act.deopt_result, nullptr);
    } else if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_RuntimeError, "native unit exited with unhandled status");
    }
    substrate::release_unit_pin(unit);
    return result;
}

} // namespace

substrate::compiled_unit* ensure_callee_unit(
    PyFunctionObject* callee_fn, const prim::val_rep* arg_reps,
    uint8_t arity, uint8_t expected_rets) noexcept {
    if (callee_fn == nullptr || !PyFunction_Check(callee_fn) || arity > 15u) return nullptr;
    auto* co = reinterpret_cast<PyCodeObject*>(callee_fn->func_code);
    prim::reject_reason reason = V16_REJECT_NONE;
    if (co == nullptr || co->co_argcount != arity || !check_code_eligible(co, true, reason))
        return nullptr;
    FnMeta* m = get_or_create_fn_meta(callee_fn);
    if (m == nullptr || m->demoted.load(std::memory_order_acquire)) return nullptr;
    const bool use_spec = (arity <= 5u);
    const prim::sig_key key = sig_key_from_reps(arg_reps, arity, use_spec);
    auto pin_matching = [&]() noexcept -> substrate::compiled_unit* {
        for (size_t i = 0; i < 4u; ++i) {
            if (!m->slots[i].occupied.load(std::memory_order_acquire)) continue;
            if (i < 3u && std::memcmp(&m->slots[i].key, &key, sizeof(prim::sig_key)) != 0) continue;
            if (substrate::compiled_unit* u = substrate::try_pin_unit(m->slots[i].unit)) {
                const auto* ud = static_cast<const UnitRuntimeData*>(u->reclaim_ctx);
                if (ud != nullptr && ud->bool_const_mask == 0u &&
                    ud->ret_count == expected_rets &&
                    std::equal(arg_reps, arg_reps + arity, ud->arg_reps)) {
                    return u;
                }
                substrate::release_unit_pin(u);
            }
        }
        return nullptr;
    };
    if (auto* existing = pin_matching()) return existing;
    CompileLatchGuard latch(m);
    if (!latch.won || !consume_compile_fuel()) return nullptr;
    CompileRequest req{};
    req.fn             = callee_fn;
    req.meta           = m;
    req.nargs          = arity;
    req.explicit_reps  = arg_reps;
    req.widened_mask   = m->widened_local_mask.load(std::memory_order_acquire);
    req.expected_rets  = expected_rets;
    req.use_type_hints = global_type_hints_enabled() &&
                         !m->distrust_hints.load(std::memory_order_acquire);
    req.force_generic  = !use_spec;
    req.install_exec   = true;
    CompileOutcome out = compile_py315_function(req);
    if (out.unit == nullptr || out.ud->ret_count != expected_rets) {
        if (out.unit != nullptr) discard_unpublished_unit(out.unit, out.ud.release());
        return nullptr;
    }
    UnitRuntimeData* raw_ud = out.ud.release();
    if (!publish_compiled_unit(m, out.key, out.is_generic, out.unit, raw_ud, out.dep_epoch)) {
        discard_unpublished_unit(out.unit, raw_ud);
        return nullptr;
    }
    return pin_matching();
}

} // namespace v16::py
