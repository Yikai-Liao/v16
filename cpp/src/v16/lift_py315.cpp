// SPDX-License-Identifier: MIT
#include "lift_py315.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>

#include "cpython_core_island.hpp"
#include <opcode_ids.h>

namespace v16::py {
namespace {

uint8_t base_op(uint8_t op, const uint8_t* deopt) noexcept { return deopt[op]; }

}   // namespace

/// Lift straight-line scalar CPython 3.15 wordcode into primitive SSA.
LiftOutput lift_py315_to_prim(
    PyFunctionObject*              fn,
    std::span<const prim::val_rep> param_reps,
    bool                           is_free_threaded,
    substrate::compile_arena&      arena
) noexcept {
    LiftOutput out{};
    if (fn == nullptr || !PyFunction_Check(reinterpret_cast<PyObject*>(fn))) {
        out.status = LiftStatus::UnsupportedCodeFlags;
        return out;
    }
    PyObject* code_obj = PyFunction_GetCode(reinterpret_cast<PyObject*>(fn));
    if (code_obj == nullptr || !PyCode_Check(code_obj)) {
        out.status = LiftStatus::UnsupportedCodeFlags;
        return out;
    }
    auto* co = reinterpret_cast<PyCodeObject*>(code_obj);
    if ((co->co_flags
         & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR | CO_VARARGS | CO_VARKEYWORDS))
            != 0
        || co->co_kwonlyargcount != 0 || co->co_ncellvars != 0 || co->co_nfreevars != 0
        || param_reps.size() != static_cast<size_t>(co->co_argcount)) {
        out.status = LiftStatus::UnsupportedCodeFlags;
        return out;
    }
    const auto             nlocals = static_cast<uint16_t>(co->co_nlocals);
    prim::prim_graph       resume_g(arena, nlocals);
    prim::slot_ssa_builder ssa(resume_g, nlocals, static_cast<uint16_t>(co->co_stacksize + 8));
    substrate::arena_vec<prim::val_rep> local_reps(arena);
    substrate::arena_vec<uint8_t>       local_bound(arena);
    substrate::arena_vec<prim::val_rep> stack_reps(arena);
    if (!local_reps.resize(nlocals, prim::val_rep::obj_ref) || !local_bound.resize(nlocals, 0u)
        || !stack_reps.resize(static_cast<size_t>(co->co_stacksize) + 16, prim::val_rep::obj_ref)) {
        out.status = LiftStatus::ArenaOom;
        return out;
    }
    for (Py_ssize_t i = 0; i < co->co_argcount; ++i) {
        local_reps[static_cast<size_t>(i)]  = param_reps[static_cast<size_t>(i)];
        local_bound[static_cast<size_t>(i)] = 1u;
        (void)ssa.bind_entry_param(static_cast<uint16_t>(i), param_reps[static_cast<size_t>(i)]);
    }
    ssa.begin_block(0u);

    Py_ssize_t  code_len = 0;
    const auto* units    = core::code_units(co, code_len);
    const auto* deopt    = core::opcode_deopt_table();
    const auto* caches   = core::opcode_caches_table();
    if (units == nullptr || deopt == nullptr || caches == nullptr || code_len <= 0) {
        out.status = LiftStatus::UnsupportedCodeFlags;
        return out;
    }
    core::CoreLineCursor line_cursor{};
    core::line_cursor_init(co, line_cursor);
    uint32_t ext      = 0;
    uint32_t sp       = 0;
    bool     returned = false;
    auto     pop      = [&]() {
        if (sp == 0) return prim::val<prim::any_rep>{};
        return prim::val<prim::any_rep>{--sp};
    };
    (void)pop;
    for (Py_ssize_t pc = 0; pc < code_len;) {
        const uint32_t off  = static_cast<uint32_t>(pc * 2);
        const uint8_t  raw  = units[pc].code;
        const uint8_t  op   = base_op(raw, deopt);
        const uint32_t arg  = (ext << 8) | units[pc].arg;
        const uint32_t next = static_cast<uint32_t>(pc + 1 + caches[raw]);
        const int32_t  line = static_cast<int32_t>(
            core::line_cursor_advance(line_cursor, static_cast<int32_t>(off), co->co_firstlineno)
        );
        ssa.set_loc(off, line);
        ssa.emit().set_loc(off, line);
        auto push = [&](prim::val<prim::any_rep> v, prim::val_rep rep) {
            ssa.push_eval(0, v);
            if (sp < stack_reps.size()) stack_reps[sp++] = rep;
        };
        auto read_local = [&](uint32_t slot) {
            return ssa.read_local(0, static_cast<uint16_t>(slot), local_reps[slot]);
        };
        auto add_cutpoint = [&](uint16_t cp_id) {
            prim::cutpoint_desc cp{};
            cp.cutpoint_id = cp_id;
            cp.bc_offset   = off;
            substrate::arena_vec<prim::slot_binding> bindings(arena);
            for (uint16_t slot = 0; slot < nlocals; ++slot) {
                if (local_bound[slot]) {
                    const auto value = read_local(slot);
                    (void)bindings.push_back({value.id, slot, local_reps[slot]});
                }
            }
            cp.resume_ev_idx   = static_cast<uint32_t>(resume_g.local_events.size());
            cp.resume_prim_pc  = static_cast<uint32_t>(resume_g.nodes.size());
            cp.slot_count      = static_cast<uint16_t>(bindings.size());
            cp.slot_map_offset = prim::encode_slot_map(resume_g, bindings);
            (void)resume_g.cutpoints.push_back(cp);
        };
        if (op == EXTENDED_ARG) {
            ext = arg;
            pc++;
            continue;
        }
        ext = 0;
        if (op == RESUME || op == NOP) {
        }
#ifdef LOAD_SMALL_INT
        else if (op == LOAD_SMALL_INT) {
            auto v = ssa.emit().constant<int64_t>(static_cast<int64_t>(arg));
            push(v, prim::val_rep::i64);
        }
#endif
        else if (op == LOAD_CONST) {
            if (arg >= static_cast<uint32_t>(PyTuple_GET_SIZE(co->co_consts))) goto unsupported;
            PyObject* c = PyTuple_GET_ITEM(co->co_consts, arg);
            if (PyBool_Check(c)) goto unsupported;
            if (PyLong_CheckExact(c)) {
                int             overflow = 0;
                const long long value    = PyLong_AsLongLongAndOverflow(c, &overflow);
                if (overflow != 0 || PyErr_Occurred()) {
                    PyErr_Clear();
                    goto unsupported;
                }
                auto v = ssa.emit().constant<int64_t>(value);
                push(v, prim::val_rep::i64);
            } else if (PyFloat_CheckExact(c)) {
                auto v = ssa.emit().constant<double>(PyFloat_AS_DOUBLE(c));
                push(v, prim::val_rep::f64);
            } else
                goto unsupported;
        } else if (
            op == LOAD_FAST || op == LOAD_FAST_CHECK
#ifdef LOAD_FAST_BORROW
            || op == LOAD_FAST_BORROW
#endif
        ) {
            if (arg >= nlocals || !local_bound[arg]) goto unsupported;
            push(read_local(arg), local_reps[arg]);
        } else if (
            op == LOAD_FAST_LOAD_FAST
#ifdef LOAD_FAST_BORROW_LOAD_FAST_BORROW
            || op == LOAD_FAST_BORROW_LOAD_FAST_BORROW
#endif
        ) {
            const uint32_t a = (arg >> 4) & 15, b = arg & 15;
            if (a >= nlocals || b >= nlocals || !local_bound[a] || !local_bound[b])
                goto unsupported;
            push(read_local(a), local_reps[a]);
            push(read_local(b), local_reps[b]);
        } else if (op == STORE_FAST) {
            if (arg >= nlocals || sp == 0) goto unsupported;
            auto v = ssa.pop_eval(0);
            --sp;
            local_reps[arg]  = stack_reps[sp];
            local_bound[arg] = 1u;
            ssa.write_local(0, static_cast<uint16_t>(arg), v);
        } else if (op == STORE_FAST_STORE_FAST) {
            const uint32_t a = (arg >> 4) & 15, b = arg & 15;
            if (a >= nlocals || b >= nlocals || sp < 2) goto unsupported;
            auto vb = ssa.pop_eval(0);
            --sp;
            auto va = ssa.pop_eval(0);
            --sp;
            local_reps[a]  = stack_reps[sp];
            local_bound[a] = 1u;
            ssa.write_local(0, static_cast<uint16_t>(a), va);
            local_reps[b]  = stack_reps[sp + 1];
            local_bound[b] = 1u;
            ssa.write_local(0, static_cast<uint16_t>(b), vb);
        } else if (op == STORE_FAST_LOAD_FAST) {
            const uint32_t a = (arg >> 4) & 15, b = arg & 15;
            if (a >= nlocals || b >= nlocals || sp == 0) goto unsupported;
            auto v = ssa.pop_eval(0);
            --sp;
            local_reps[a]  = stack_reps[sp];
            local_bound[a] = 1u;
            if (!local_bound[b]) goto unsupported;
            ssa.write_local(0, static_cast<uint16_t>(a), v);
            push(read_local(b), local_reps[b]);
        } else if (op == UNARY_NEGATIVE) {
            if (sp == 0) goto unsupported;
            const auto rep = stack_reps[sp - 1];
            auto       x   = ssa.pop_eval(0);
            --sp;
            if (rep == prim::val_rep::f64) {
                push(ssa.emit().unary<double>(prim::unary_kind::neg, {x.id}), rep);
            } else if (rep == prim::val_rep::i64) {
                const uint16_t cp_id = static_cast<uint16_t>(resume_g.cutpoints.size());
                add_cutpoint(cp_id);
                push(
                    ssa.emit().unary<int64_t>(
                        prim::unary_kind::neg, {x.id}, prim::ovf_policy::deopt_on_ovf, cp_id
                    ),
                    rep
                );
            } else {
                goto unsupported;
            }
        } else if (op == BINARY_OP) {
            if (sp < 2) goto unsupported;
            auto rhs = ssa.pop_eval(0);
            --sp;
            auto lhs = ssa.pop_eval(0);
            --sp;
            const auto lhs_rep = stack_reps[sp];
            const auto rhs_rep = stack_reps[sp + 1];
            if (lhs_rep != rhs_rep) goto unsupported;
            const auto rep      = lhs_rep;
            const bool divmod   = arg == 2 || arg == 15 || arg == 6 || arg == 19;
            const bool bitwise  = arg == 1 || arg == 14 || arg == 7 || arg == 20 || arg == 12
                                  || arg == 25 || arg == 3 || arg == 16 || arg == 9 || arg == 22;
            const bool true_div = arg == 11 || arg == 24;
            if ((rep == prim::val_rep::i64 && true_div)
                || (rep == prim::val_rep::f64 && (divmod || bitwise)))
                goto unsupported;
            const uint16_t cp_id = static_cast<uint16_t>(resume_g.cutpoints.size());
            if (arg == 0 || arg == 13 || arg == 10 || arg == 23 || arg == 5 || arg == 18 || arg == 1
                || arg == 14 || arg == 7 || arg == 20 || arg == 12 || arg == 25 || arg == 3
                || arg == 16 || arg == 9 || arg == 22 || arg == 11 || arg == 24 || divmod) {
                prim::binary_kind kind{};
                if (arg == 0 || arg == 13)
                    kind = prim::binary_kind::add;
                else if (arg == 10 || arg == 23)
                    kind = prim::binary_kind::sub;
                else if (arg == 5 || arg == 18)
                    kind = prim::binary_kind::mul;
                else if (arg == 1 || arg == 14)
                    kind = prim::binary_kind::bit_and;
                else if (arg == 7 || arg == 20)
                    kind = prim::binary_kind::bit_or;
                else if (arg == 12 || arg == 25)
                    kind = prim::binary_kind::bit_xor;
                else if (arg == 3 || arg == 16)
                    kind = prim::binary_kind::shl;
                else if (arg == 9 || arg == 22)
                    kind = prim::binary_kind::shr;
                else if (arg == 11 || arg == 24)
                    kind = prim::binary_kind::div_ieee;
                if (rep == prim::val_rep::i64 && kind != prim::binary_kind::bit_and
                    && kind != prim::binary_kind::bit_or && kind != prim::binary_kind::bit_xor) {
                    add_cutpoint(cp_id);
                }
                if (divmod) {
                    auto v = ssa.emit().divmod_floor<int64_t>(
                        (arg == 2 || arg == 15) ? prim::divmod_kind::floor_div :
                                                  prim::divmod_kind::floor_mod,
                        {lhs.id},
                        {rhs.id},
                        cp_id
                    );
                    push(v, prim::val_rep::i64);
                } else if (rep == prim::val_rep::f64) {
                    if (kind == prim::binary_kind::div_ieee) {
                        add_cutpoint(cp_id);
                        push(
                            ssa.emit().binary<double>(
                                kind,
                                {lhs.id},
                                {rhs.id},
                                prim::ovf_policy::deopt_on_zero_or_neg,
                                cp_id
                            ),
                            rep
                        );
                    } else {
                        push(ssa.emit().binary<double>(kind, {lhs.id}, {rhs.id}), rep);
                    }
                } else {
                    const bool non_trapping_bitwise = kind == prim::binary_kind::bit_and
                                                      || kind == prim::binary_kind::bit_or
                                                      || kind == prim::binary_kind::bit_xor;
                    push(
                        ssa.emit().binary<int64_t>(
                            kind,
                            {lhs.id},
                            {rhs.id},
                            non_trapping_bitwise ? prim::ovf_policy::wrap :
                                                   prim::ovf_policy::deopt_on_ovf,
                            non_trapping_bitwise ? 0u : cp_id
                        ),
                        rep
                    );
                }
            } else
                goto unsupported;
        } else if (op == RETURN_VALUE) {
            if (sp == 0) goto unsupported;
            auto value = ssa.pop_eval(0);
            --sp;
            ssa.emit_return(std::span<const prim::val<prim::any_rep>>(&value, 1));
            returned = true;
            break;
#ifdef RETURN_CONST
        } else if (op == RETURN_CONST) {
            if (arg >= static_cast<uint32_t>(PyTuple_GET_SIZE(co->co_consts))) goto unsupported;
            PyObject* c = PyTuple_GET_ITEM(co->co_consts, arg);
            if (PyBool_Check(c)) goto unsupported;
            prim::val<prim::any_rep> value{};
            if (PyLong_CheckExact(c)) {
                int             overflow = 0;
                const long long integer  = PyLong_AsLongLongAndOverflow(c, &overflow);
                if (overflow != 0 || PyErr_Occurred()) {
                    PyErr_Clear();
                    goto unsupported;
                }
                value = ssa.emit().constant<int64_t>(integer);
            } else if (PyFloat_CheckExact(c)) {
                value = ssa.emit().constant<double>(PyFloat_AS_DOUBLE(c));
            } else {
                goto unsupported;
            }
            ssa.emit_return(std::span<const prim::val<prim::any_rep>>(&value, 1));
            returned = true;
            break;
#endif
        } else
            goto unsupported;
        pc = next;
        continue;
    unsupported:
        out.status              = LiftStatus::UnsupportedOpcode;
        out.offending_opcode    = op;
        out.offending_bc_offset = off;
        break;
    }
    if (out.status == LiftStatus::Ok && !returned) {
        out.status = LiftStatus::UnsupportedOpcode;
        return out;
    }
    if (out.status == LiftStatus::Ok) {
        if (!ssa.finalize())
            out.status = LiftStatus::StackMismatch;
        else {
            out.opt_g = prim::project_opt_graph(resume_g);
            if (out.opt_g == nullptr || !prim::simplify_graph(*out.opt_g, &out.metrics)
                || !prim::sroa_containers(*out.opt_g, &out.metrics)
                || !prim::materialize_ownership(*out.opt_g, is_free_threaded, &out.metrics)) {
                out.status = LiftStatus::ArenaOom;
            } else {
                out.verify = prim::verify_graph(*out.opt_g, &resume_g, is_free_threaded);
                if (!out.verify.ok())
                    out.status = LiftStatus::VerifyFailed;
                else
                    out.frozen_resume_g = prim::freeze_prim_graph(resume_g);
            }
        }
    }
    return out;
}
}   // namespace v16::py
