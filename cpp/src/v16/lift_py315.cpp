// SPDX-License-Identifier: MIT
#include "lift_py315.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

#include "runtime/island.hpp"
#include <opcode_ids.h>

namespace v16::py {
namespace {

struct StackVal {
    prim::val<prim::any_rep> v;
    prim::val_rep            rep;
};

struct decoded {
    uint32_t pc   = 0;
    uint32_t next = 0;
    uint32_t arg  = 0;
    uint8_t  raw  = 0;
    uint8_t  op   = 0;
};

constexpr uint8_t LIFT_RANGE_CALL       = 240;
constexpr uint8_t LIFT_RANGE_FOR_ITER   = 241;
constexpr uint8_t LIFT_RANGE_STORE_LOAD = 242;
constexpr uint8_t LIFT_RANGE_STORE      = 243;

struct block_state {
    bool                       reachable = false;
    bool                       seeded    = false;
    std::vector<prim::val_rep> locals;
    std::vector<uint8_t>       bound;
    std::vector<prim::val_rep> stack;
};

bool is_conditional(uint8_t op) noexcept {
    return op == POP_JUMP_IF_FALSE || op == POP_JUMP_IF_TRUE;
}
bool binary_kind_for(uint32_t arg, prim::binary_kind& kind) noexcept {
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
    else
        return false;
    return true;
}

bool transfer_one(
    const decoded&              ins,
    std::vector<prim::val_rep>& locals,
    std::vector<uint8_t>&       bound,
    std::vector<prim::val_rep>& stack
) noexcept {
    const auto pop = [&]() {
        if (stack.empty()) return prim::val_rep::obj_ref;
        const auto r = stack.back();
        stack.pop_back();
        return r;
    };
    const auto     push = [&](prim::val_rep r) { stack.push_back(r); };
    const uint32_t a    = ins.arg;
    switch (ins.op) {
    case RESUME:
    case NOP:
    case NOT_TAKEN:
    case EXTENDED_ARG: return true;
#ifdef LOAD_SMALL_INT
    case LOAD_SMALL_INT: push(prim::val_rep::i64); return true;
#endif
    case LOAD_CONST:
        return true;   // The concrete constant representation is checked by the caller.
    case LOAD_FAST:
    case LOAD_FAST_CHECK:
#ifdef LOAD_FAST_BORROW
    case LOAD_FAST_BORROW:
#endif
        if (a >= locals.size() || !bound[a]) return false;
        push(locals[a]);
        return true;
#ifdef LOAD_FAST_BORROW_LOAD_FAST_BORROW
    case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
#endif
    case LOAD_FAST_LOAD_FAST: {
        const uint32_t x = (a >> 4) & 15, y = a & 15;
        if (x >= locals.size() || y >= locals.size() || !bound[x] || !bound[y]) return false;
        push(locals[x]);
        push(locals[y]);
        return true;
    }
    case STORE_FAST:
        if (a >= locals.size() || stack.empty()) return false;
        locals[a] = pop();
        bound[a]  = 1;
        return true;
    case STORE_FAST_STORE_FAST: {
        const uint32_t x = (a >> 4) & 15, y = a & 15;
        if (x >= locals.size() || y >= locals.size() || stack.size() < 2) return false;
        const auto vy = pop(), vx = pop();
        locals[x] = vx;
        bound[x]  = 1;
        locals[y] = vy;
        bound[y]  = 1;
        return true;
    }
    case STORE_FAST_LOAD_FAST: {
        const uint32_t store_slot = (a >> 4) & 15, load_slot = a & 15;
        if (store_slot >= locals.size() || stack.empty()) return false;
        locals[store_slot] = pop();
        bound[store_slot]  = 1;
        if (load_slot >= locals.size() || !bound[load_slot]) return false;
        push(locals[load_slot]);
        return true;
    }
    case POP_TOP:
        if (stack.empty()) return false;
        pop();
        return true;
    case COPY:
        if (a == 0 || a > stack.size()) return false;
        push(stack[stack.size() - a]);
        return true;
    case SWAP:
        if (a < 2 || a > stack.size()) return false;
        std::swap(stack.back(), stack[stack.size() - a]);
        return true;
    case UNARY_NEGATIVE: {
        if (stack.empty()) return false;
        const auto r = pop();
        if (r != prim::val_rep::i64 && r != prim::val_rep::f64) return false;
        push(r);
        return true;
    }
    case UNARY_INVERT:
        if (stack.empty() || pop() != prim::val_rep::i64) return false;
        push(prim::val_rep::i64);
        return true;
    case TO_BOOL:
        if (stack.empty()) return false;
        {
            const auto r = pop();
            if (r != prim::val_rep::i64 && r != prim::val_rep::f64 && r != prim::val_rep::bool_)
                return false;
            push(prim::val_rep::bool_);
        }
        return true;
    case UNARY_NOT:
        if (stack.empty() || pop() != prim::val_rep::bool_) return false;
        push(prim::val_rep::bool_);
        return true;
    case COMPARE_OP:
        if (stack.size() < 2 || (a >> 5) > 5) return false;
        {
            const auto rhs = pop(), lhs = pop();
            if (lhs != rhs
                || (lhs != prim::val_rep::i64 && lhs != prim::val_rep::f64
                    && lhs != prim::val_rep::bool_))
                return false;
            if (lhs == prim::val_rep::bool_ && (a >> 5) != 2 && (a >> 5) != 3) return false;
            push(prim::val_rep::bool_);
        }
        return true;
    case BINARY_OP: {
        if (stack.size() < 2) return false;
        const auto        rhs = pop(), lhs = pop();
        prim::binary_kind k{};
        const bool        divmod = a == 2 || a == 15 || a == 6 || a == 19;
        if (lhs != rhs || (!divmod && !binary_kind_for(a, k))) return false;
        const bool true_div = a == 11 || a == 24;
        const bool bitwise  = k == prim::binary_kind::bit_and || k == prim::binary_kind::bit_or
                              || k == prim::binary_kind::bit_xor || k == prim::binary_kind::shl
                              || k == prim::binary_kind::shr;
        if ((lhs == prim::val_rep::i64 && true_div)
            || (lhs == prim::val_rep::f64 && (divmod || bitwise)))
            return false;
        push(lhs);
        return true;
    }
    case POP_JUMP_IF_FALSE:
    case POP_JUMP_IF_TRUE: return !stack.empty() && pop() == prim::val_rep::bool_;
    case JUMP_FORWARD:
    case JUMP_BACKWARD:
    case JUMP_BACKWARD_NO_INTERRUPT: return true;
    case LIFT_RANGE_CALL: {
        if ((a != 1 && a != 2) || stack.size() < a) return false;
        for (uint32_t i = 0; i < a; ++i)
            if (pop() != prim::val_rep::i64) return false;
        push(prim::val_rep::i64);
        push(prim::val_rep::i64);
        return true;
    }
    case LIFT_RANGE_FOR_ITER:
        return stack.size() >= 2 && stack[stack.size() - 1] == prim::val_rep::i64
               && stack[stack.size() - 2] == prim::val_rep::i64;
    case LIFT_RANGE_STORE: {
        if (a >= locals.size() || stack.size() < 2 || stack.back() != prim::val_rep::i64
            || stack[stack.size() - 2] != prim::val_rep::i64)
            return false;
        locals[a] = prim::val_rep::i64;
        bound[a]  = 1;
        return true;
    }
    case LIFT_RANGE_STORE_LOAD: {
        const uint32_t store_slot = (a >> 4) & 15, load_slot = a & 15;
        if (store_slot >= locals.size() || load_slot >= locals.size() || stack.size() < 2
            || !bound[load_slot] || stack.back() != prim::val_rep::i64
            || stack[stack.size() - 2] != prim::val_rep::i64)
            return false;
        locals[store_slot] = prim::val_rep::i64;
        bound[store_slot]  = 1;
        push(locals[load_slot]);
        return true;
    }
    case END_FOR: return true;
    case POP_ITER:
        if (stack.size() < 2) return false;
        pop();
        pop();
        return true;
    case RETURN_VALUE: return stack.size() == 1;
#ifdef RETURN_CONST
    case RETURN_CONST: return stack.empty();
#endif
    default: return false;
    }
}

}   // namespace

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
    for (const auto rep : param_reps) {
        if (rep != prim::val_rep::i64 && rep != prim::val_rep::f64 && rep != prim::val_rep::bool_
            && rep != prim::val_rep::obj_ref) {
            out.status = LiftStatus::UnsupportedCodeFlags;
            return out;
        }
    }

    Py_ssize_t  code_len = 0;
    const auto* units    = island::direct_code_units(co, code_len);
    if (!units || code_len <= 0) {
        out.status = LiftStatus::UnsupportedCodeFlags;
        return out;
    }

    std::vector<decoded>  code;
    std::vector<uint8_t>  starts(static_cast<size_t>(code_len), 0);
    std::vector<uint32_t> leaders{0};
    for (Py_ssize_t pc = 0; pc < code_len;) {
        const uint32_t cur = static_cast<uint32_t>(pc);
        uint32_t       ext = 0;
        while (pc < code_len
               && island::base_opcode(static_cast<uint8_t>(units[pc] & 0xffu)) == EXTENDED_ARG) {
            ext = (ext << 8) | static_cast<uint8_t>(units[pc] >> 8);
            ++pc;
        }
        if (pc >= code_len) {
            out.status = LiftStatus::UnsupportedOpcode;
            return out;
        }
        const uint8_t  real_raw = static_cast<uint8_t>(units[pc] & 0xffu);
        const uint8_t  real_op  = island::base_opcode(real_raw);
        const uint32_t arg      = (ext << 8) | static_cast<uint8_t>(units[pc] >> 8);
        const uint32_t next = static_cast<uint32_t>(pc + 1 + island::inline_cache_units(real_raw));
        starts[static_cast<size_t>(cur)] = 1;
        starts[static_cast<size_t>(pc)]  = 1;
        code.push_back({cur, next, arg, real_raw, real_op});
        uint32_t target     = 0;
        bool     has_target = false;
        if (real_op == JUMP_FORWARD || real_op == POP_JUMP_IF_FALSE || real_op == POP_JUMP_IF_TRUE
            || real_op == FOR_ITER) {
            target     = next + arg;
            has_target = true;
        } else if (real_op == JUMP_BACKWARD || real_op == JUMP_BACKWARD_NO_INTERRUPT) {
            if (arg > next) {
                out.status = LiftStatus::UnsupportedOpcode;
                return out;
            }
            target     = next - arg;
            has_target = true;
        }
        if (has_target) {
            if (target >= static_cast<uint32_t>(code_len)) {
                out.status = LiftStatus::UnsupportedOpcode;
                return out;
            }
            leaders.push_back(target);
            if (next < static_cast<uint32_t>(code_len)) leaders.push_back(next);
        } else if (
            (
                real_op == RETURN_VALUE
#ifdef RETURN_CONST
                || real_op == RETURN_CONST
#endif
            )
            && next < static_cast<uint32_t>(code_len)
        ) {
            leaders.push_back(next);
        }
        pc = next;
    }
    // Recognize canonical range loops before CFG construction. The builtin identity is
    // guarded by the caller's watched-builtins dependency; the loop itself stays unboxed.
    struct range_loop_info {
        uint32_t back_pc;
    };
    std::vector<range_loop_info> range_loops;
    auto                         is_int_input = [](const decoded& ins) {
        return ins.op == LOAD_SMALL_INT || ins.op == LOAD_FAST || ins.op == LOAD_FAST_CHECK
#ifdef LOAD_FAST_BORROW
               || ins.op == LOAD_FAST_BORROW
#endif
            ;
    };
    PyObject* range_name = PyUnicode_InternFromString("range");
    if (range_name == nullptr) { PyErr_Clear(); }
    for (size_t i = 0; range_name != nullptr && i < code.size(); ++i) {
        if (code[i].op != FOR_ITER || i < 3 || code[i - 1].op != GET_ITER || code[i - 2].op != CALL
            || (code[i - 2].arg != 1 && code[i - 2].arg != 2))
            continue;
        const uint32_t nargs             = code[i - 2].arg;
        const bool     packed_range_args = nargs == 2
#ifdef LOAD_FAST_BORROW_LOAD_FAST_BORROW
                                       && code[i - 3].op == LOAD_FAST_BORROW_LOAD_FAST_BORROW
#else
                                       && code[i - 3].op == LOAD_FAST_LOAD_FAST
#endif
            ;
        const size_t prefix = packed_range_args ? 4 : static_cast<size_t>(nargs + 3);
        if (i < prefix) continue;
        const size_t global_index = i - prefix;
        if (global_index >= code.size() || code[global_index].op != LOAD_GLOBAL
            || (code[global_index].arg >> 1)
                   >= static_cast<uint32_t>(PyTuple_GET_SIZE(co->co_names)))
            continue;
        PyObject* name = PyTuple_GET_ITEM(co->co_names, code[global_index].arg >> 1);
        if (PyUnicode_Compare(name, range_name) != 0) continue;
        bool valid_args = packed_range_args;
        if (!packed_range_args) {
            valid_args = true;
            for (uint32_t j = 0; j < nargs; ++j)
                valid_args = valid_args && is_int_input(code[global_index + 1 + j]);
        }
        if (!valid_args || fn->func_globals == nullptr || !PyDict_CheckExact(fn->func_globals)
            || fn->func_builtins == nullptr || !PyDict_CheckExact(fn->func_builtins))
            continue;
        PyObject* global_value = PyDict_GetItemWithError(fn->func_globals, range_name);
        if (global_value != nullptr || PyErr_Occurred()) {
            PyErr_Clear();
            continue;
        }
        PyObject* builtin_value = PyDict_GetItemWithError(fn->func_builtins, range_name);
        if (builtin_value != reinterpret_cast<PyObject*>(&PyRange_Type)) continue;
        if (i + 1 >= code.size()
            || (code[i + 1].op != STORE_FAST_LOAD_FAST && code[i + 1].op != STORE_FAST))
            continue;
        const bool     combined_store_load = code[i + 1].op == STORE_FAST_LOAD_FAST;
        const uint32_t target_pc           = code[i].next + code[i].arg;
        uint32_t       back_pc             = 0;
        for (size_t j = i + 1; j < code.size(); ++j) {
            if ((code[j].op == JUMP_BACKWARD || code[j].op == JUMP_BACKWARD_NO_INTERRUPT)
                && code[j].next >= code[j].arg && code[j].next - code[j].arg == code[i].pc) {
                back_pc = code[j].pc;
                break;
            }
        }
        if (back_pc == 0 || target_pc >= static_cast<uint32_t>(code_len)) continue;
        range_loops.push_back({back_pc});
        code[global_index].op = NOP;
        code[i - 2].op        = LIFT_RANGE_CALL;
        code[i - 1].op        = NOP;
        code[i].op            = LIFT_RANGE_FOR_ITER;
        code[i + 1].op        = combined_store_load ? LIFT_RANGE_STORE_LOAD : LIFT_RANGE_STORE;
        out.watched_builtins  = true;
    }
    Py_XDECREF(range_name);
    std::sort(leaders.begin(), leaders.end());
    leaders.erase(std::unique(leaders.begin(), leaders.end()), leaders.end());
    for (uint32_t p : leaders) {
        if (p >= static_cast<uint32_t>(code_len) || !starts[p]) {
            out.status = LiftStatus::UnsupportedOpcode;
            return out;
        }
    }
    const size_t         bcount = leaders.size();
    std::vector<int32_t> pc_to_bb(static_cast<size_t>(code_len), -1);
    for (size_t b = 0; b < bcount; ++b) pc_to_bb[leaders[b]] = static_cast<int32_t>(b);
    std::vector<size_t> code_block(code.size());
    for (size_t i = 0; i < code.size(); ++i) {
        auto it       = std::upper_bound(leaders.begin(), leaders.end(), code[i].pc);
        code_block[i] = static_cast<size_t>(std::distance(leaders.begin(), it) - 1);
    }
    std::vector<std::vector<const decoded*>> blocks(bcount);
    for (const auto& ins : code) blocks[code_block[&ins - code.data()]].push_back(&ins);

    const uint16_t           nlocals = static_cast<uint16_t>(co->co_nlocals);
    std::vector<block_state> states(bcount);
    for (auto& s : states) {
        s.locals.resize(nlocals, prim::val_rep::obj_ref);
        s.bound.resize(nlocals, 0);
    }
    states[0].reachable = states[0].seeded = true;
    for (Py_ssize_t i = 0; i < co->co_argcount; ++i) {
        states[0].locals[static_cast<size_t>(i)] = param_reps[static_cast<size_t>(i)];
        states[0].bound[static_cast<size_t>(i)]  = 1;
    }

    auto merge = [&](size_t dst, const block_state& src) {
        auto& d       = states[dst];
        bool  changed = !d.reachable || !d.seeded;
        if (!d.seeded) {
            d.locals = src.locals;
            d.bound  = src.bound;
            d.stack  = src.stack;
            d.seeded = true;
        } else {
            if (d.stack != src.stack) {
                out.status = LiftStatus::StackMismatch;
                return false;
            }
            for (size_t i = 0; i < nlocals; ++i) {
                if (d.bound[i] && src.bound[i] && d.locals[i] != src.locals[i]) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    return false;
                }
                const bool same = d.bound[i] && src.bound[i] && d.locals[i] == src.locals[i];
                if (d.bound[i] != static_cast<uint8_t>(same)) {
                    d.bound[i] = same;
                    changed    = true;
                }
            }
        }
        if (!d.reachable) {
            d.reachable = true;
            changed     = true;
        }
        return changed;
    };

    std::queue<size_t> work;
    work.push(0);
    while (!work.empty() && out.status == LiftStatus::Ok) {
        const size_t b = work.front();
        work.pop();
        block_state cur = states[b];
        bool        bad = false;
        for (const decoded* ins : blocks[b]) {
            if (ins->op == LOAD_CONST) {
                if (ins->arg >= static_cast<uint32_t>(PyTuple_GET_SIZE(co->co_consts))) {
                    bad = true;
                    break;
                }
                PyObject* c = PyTuple_GET_ITEM(co->co_consts, ins->arg);
                if (PyLong_CheckExact(c) && !PyBool_Check(c))
                    cur.stack.push_back(prim::val_rep::i64);
                else if (PyFloat_CheckExact(c))
                    cur.stack.push_back(prim::val_rep::f64);
                else if (PyBool_Check(c))
                    cur.stack.push_back(prim::val_rep::bool_);
                else {
                    bad = true;
                    break;
                }
            } else if (ins->op == LOAD_SMALL_INT) {
                cur.stack.push_back(prim::val_rep::i64);
            } else if (!transfer_one(*ins, cur.locals, cur.bound, cur.stack)) {
                bad = true;
                break;
            }
        }
        if (bad) {
            out.status              = LiftStatus::UnsupportedOpcode;
            out.offending_opcode    = blocks[b].empty() ? 0 : blocks[b].back()->op;
            out.offending_bc_offset = blocks[b].empty() ? 0 : blocks[b].back()->pc * 2;
            return out;
        }
        const decoded* last = blocks[b].empty() ? nullptr : blocks[b].back();
        if (!last) continue;
        std::vector<size_t> succ;
        if (is_conditional(last->op)) {
            const size_t taken = static_cast<size_t>(pc_to_bb[last->next + last->arg]);
            const size_t fall  = static_cast<size_t>(pc_to_bb[last->next]);
            succ               = {taken, fall};
        } else if (last->op == LIFT_RANGE_FOR_ITER) {
            succ
                = {static_cast<size_t>(pc_to_bb[last->next]),
                   static_cast<size_t>(pc_to_bb[last->next + last->arg])};
        } else if (last->op == JUMP_FORWARD) {
            succ = {static_cast<size_t>(pc_to_bb[last->next + last->arg])};
        } else if (last->op == JUMP_BACKWARD || last->op == JUMP_BACKWARD_NO_INTERRUPT) {
            succ = {static_cast<size_t>(pc_to_bb[last->next - last->arg])};
        } else if (last->op != RETURN_VALUE && b + 1 < bcount) {
            succ = {b + 1};
        }
        for (size_t s : succ)
            if (s < bcount && merge(s, cur)) work.push(s);
    }
    if (out.status != LiftStatus::Ok) return out;

    prim::prim_graph       resume_g(arena, nlocals);
    prim::slot_ssa_builder ssa(resume_g, nlocals, static_cast<uint16_t>(co->co_stacksize + 16));
    for (Py_ssize_t i = 0; i < co->co_argcount; ++i)
        (void)ssa.bind_entry_param(static_cast<uint16_t>(i), param_reps[static_cast<size_t>(i)]);
    std::vector<int32_t> dense_bb(bcount, -1);
    std::vector<size_t>  reachable_blocks;
    for (size_t old = 0; old < bcount; ++old) {
        if (states[old].reachable) {
            dense_bb[old] = static_cast<int32_t>(reachable_blocks.size());
            reachable_blocks.push_back(old);
        }
    }
    // Trapping scalar work in a recognized pure loop deopts to function entry, not a
    // synthetic range iterator stack that CPython cannot resume.
    uint16_t range_entry_cp = UINT16_MAX;
    for (size_t current = 0; current < reachable_blocks.size(); ++current) {
        const size_t b = reachable_blocks[current];
        ssa.set_entry_eval_depth(
            static_cast<uint32_t>(current), static_cast<uint16_t>(states[b].stack.size())
        );
        ssa.begin_block(static_cast<uint32_t>(current));
        std::vector<prim::val_rep> reps       = states[b].stack;
        bool                       terminated = false;
        for (const decoded* ins : blocks[b]) {
            const uint32_t off  = ins->pc * 2;
            const int32_t  line = PyCode_Addr2Line(co, static_cast<int>(off));
            ssa.set_loc(off, line);
            ssa.emit().set_loc(off, line);
            auto push = [&](prim::val<prim::any_rep> v, prim::val_rep r) {
                ssa.push_eval(static_cast<uint32_t>(current), v);
                reps.push_back(r);
            };
            auto pop = [&]() -> StackVal {
                if (reps.empty()) return {};
                const auto r = reps.back();
                reps.pop_back();
                return {ssa.pop_eval(static_cast<uint32_t>(current)), r};
            };
            auto read_local = [&](uint32_t slot) {
                return ssa.read_local(
                    static_cast<uint32_t>(current),
                    static_cast<uint16_t>(slot),
                    states[b].locals[slot]
                );
            };
            auto add_cutpoint
                = [&](uint32_t off, uint16_t cp_id, std::span<const StackVal> extra_vals) -> bool {
                prim::cutpoint_desc cp{};
                cp.cutpoint_id = cp_id;
                cp.bc_offset   = off;
                substrate::arena_vec<prim::slot_binding> bindings(arena);
                for (uint16_t slot = 0; slot < nlocals; ++slot)
                    if (states[b].bound[slot]) {
                        auto v = read_local(slot);
                        (void)bindings.push_back({v.id, slot, states[b].locals[slot]});
                    }
                uint32_t              temp_slot = nlocals;
                std::vector<StackVal> live;
                live.reserve(reps.size());
                for (size_t i = 0; i < reps.size(); ++i) live.push_back(pop());
                for (auto it = live.rbegin(); it != live.rend(); ++it) push(it->v, it->rep);
                auto bind_temp = [&](const StackVal& item) {
                    for (const auto& binding : bindings)
                        if (binding.ssa_val_id == item.v.id) return true;
                    if (temp_slot >= V16_MAX_LOCALS) return false;
                    (void)bindings.push_back(
                        {item.v.id, static_cast<uint16_t>(temp_slot++), item.rep}
                    );
                    return true;
                };
                for (const auto& item : live)
                    if (!bind_temp(item)) {
                        out.status = LiftStatus::UnsupportedOpcode;
                        return false;
                    }
                for (const auto& item : extra_vals)
                    if (!bind_temp(item)) {
                        out.status = LiftStatus::UnsupportedOpcode;
                        return false;
                    }
                cp.resume_ev_idx   = static_cast<uint32_t>(resume_g.local_events.size());
                cp.resume_prim_pc  = static_cast<uint32_t>(resume_g.nodes.size());
                cp.slot_count      = static_cast<uint16_t>(bindings.size());
                cp.slot_map_offset = prim::encode_slot_map(resume_g, bindings);
                (void)resume_g.cutpoints.push_back(cp);
                return true;
            };
            if (current == 0 && !range_loops.empty() && range_entry_cp == UINT16_MAX) {
                range_entry_cp = static_cast<uint16_t>(resume_g.cutpoints.size());
                if (!add_cutpoint(0, range_entry_cp, {})) break;
            }
            const uint32_t a = ins->arg;
            if (ins->op == RESUME || ins->op == NOP || ins->op == NOT_TAKEN) continue;
            if (ins->op == LOAD_CONST) {
                if (a >= static_cast<uint32_t>(PyTuple_GET_SIZE(co->co_consts))) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                PyObject* c = PyTuple_GET_ITEM(co->co_consts, a);
                if (PyLong_CheckExact(c) && !PyBool_Check(c)) {
                    auto v = ssa.emit().constant<int64_t>(PyLong_AsLongLong(c));
                    push(v, prim::val_rep::i64);
                } else if (PyFloat_CheckExact(c)) {
                    auto v = ssa.emit().constant<double>(PyFloat_AS_DOUBLE(c));
                    push(v, prim::val_rep::f64);
                } else if (PyBool_Check(c)) {
                    auto v = ssa.emit().constant<bool>(c == Py_True);
                    push(v, prim::val_rep::bool_);
                } else {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
            } else if (ins->op == LOAD_SMALL_INT) {
                auto v = ssa.emit().constant<int64_t>(static_cast<int64_t>(a));
                push(v, prim::val_rep::i64);
            } else if (ins->op == LIFT_RANGE_CALL) {
                if ((a != 1 && a != 2) || reps.size() < a) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                StackVal start{};
                StackVal stop{};
                if (a == 1) {
                    stop  = pop();
                    start = {ssa.emit().constant<int64_t>(0), prim::val_rep::i64};
                } else {
                    stop  = pop();
                    start = pop();
                }
                if (start.rep != prim::val_rep::i64 || stop.rep != prim::val_rep::i64) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                push(start.v, prim::val_rep::i64);
                push(stop.v, prim::val_rep::i64);
            } else if (ins->op == LIFT_RANGE_FOR_ITER) {
                if (reps.size() < 2 || reps.back() != prim::val_rep::i64
                    || reps[reps.size() - 2] != prim::val_rep::i64) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                auto stop    = pop();
                auto current = pop();
                auto condition
                    = ssa.emit().compare<int64_t>(prim::cmp_pred::lt, {current.v.id}, {stop.v.id});
                push(current.v, prim::val_rep::i64);
                push(stop.v, prim::val_rep::i64);
                const auto fall = static_cast<uint32_t>(pc_to_bb[ins->next]);
                const auto exit = static_cast<uint32_t>(pc_to_bb[ins->next + a]);
                ssa.emit_branch(
                    {condition.id},
                    static_cast<uint32_t>(dense_bb[fall]),
                    static_cast<uint32_t>(dense_bb[exit])
                );
                terminated = true;
                break;
            } else if (ins->op == LIFT_RANGE_STORE) {
                const uint32_t store_slot = a;
                if (reps.size() < 2 || store_slot >= nlocals) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                auto stop      = pop();
                auto induction = pop();
                push(induction.v, prim::val_rep::i64);
                push(stop.v, prim::val_rep::i64);
                states[b].locals[store_slot] = prim::val_rep::i64;
                states[b].bound[store_slot]  = 1;
                ssa.write_local(
                    static_cast<uint32_t>(current), static_cast<uint16_t>(store_slot), induction.v
                );
            } else if (ins->op == LIFT_RANGE_STORE_LOAD) {
                const uint32_t store_slot = (a >> 4) & 15u, load_slot = a & 15u;
                if (reps.size() < 2 || store_slot >= nlocals || load_slot >= nlocals) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                auto stop      = pop();
                auto induction = pop();
                push(induction.v, prim::val_rep::i64);
                push(stop.v, prim::val_rep::i64);
                states[b].locals[store_slot] = prim::val_rep::i64;
                states[b].bound[store_slot]  = 1;
                ssa.write_local(
                    static_cast<uint32_t>(current), static_cast<uint16_t>(store_slot), induction.v
                );
                if (!states[b].bound[load_slot]) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                push(read_local(load_slot), states[b].locals[load_slot]);
            } else if (
                ins->op == LOAD_FAST || ins->op == LOAD_FAST_CHECK
#ifdef LOAD_FAST_BORROW
                || ins->op == LOAD_FAST_BORROW
#endif
            ) {
                if (a >= nlocals || !states[b].bound[a]) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                push(read_local(a), states[b].locals[a]);
            } else if (
                ins->op == LOAD_FAST_LOAD_FAST
#ifdef LOAD_FAST_BORROW_LOAD_FAST_BORROW
                || ins->op == LOAD_FAST_BORROW_LOAD_FAST_BORROW
#endif
            ) {
                const uint32_t x = (a >> 4) & 15, y = a & 15;
                if (x >= nlocals || y >= nlocals || !states[b].bound[x] || !states[b].bound[y]) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                push(read_local(x), states[b].locals[x]);
                push(read_local(y), states[b].locals[y]);
            } else if (ins->op == STORE_FAST) {
                if (a >= nlocals || reps.empty()) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                auto v              = pop();
                states[b].locals[a] = v.rep;
                states[b].bound[a]  = 1;
                ssa.write_local(static_cast<uint32_t>(current), a, v.v);
            } else if (ins->op == STORE_FAST_STORE_FAST) {
                const uint32_t x = (a >> 4) & 15, y = a & 15;
                if (x >= nlocals || y >= nlocals || reps.size() < 2) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                auto vy = pop(), vx = pop();
                states[b].locals[x] = vx.rep;
                states[b].bound[x]  = 1;
                ssa.write_local(static_cast<uint32_t>(current), x, vx.v);
                states[b].locals[y] = vy.rep;
                states[b].bound[y]  = 1;
                ssa.write_local(static_cast<uint32_t>(current), y, vy.v);
            } else if (ins->op == STORE_FAST_LOAD_FAST) {
                const uint32_t store_slot = (a >> 4) & 15, load_slot = a & 15;
                if (store_slot >= nlocals || reps.empty()) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                auto v                       = pop();
                states[b].locals[store_slot] = v.rep;
                states[b].bound[store_slot]  = 1;
                ssa.write_local(static_cast<uint32_t>(current), store_slot, v.v);
                if (load_slot >= nlocals || !states[b].bound[load_slot]) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                push(read_local(load_slot), states[b].locals[load_slot]);
            } else if (ins->op == END_FOR) {
                continue;
            } else if (ins->op == POP_ITER) {
                if (reps.size() < 2) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                (void)pop();
                (void)pop();
            } else if (ins->op == POP_TOP) {
                if (reps.empty()) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                (void)pop();
            } else if (ins->op == COPY || ins->op == SWAP) {
                if (a == 0 || a > reps.size() || (ins->op == SWAP && a < 2)) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                std::vector<StackVal> saved;
                saved.reserve(a);
                for (uint32_t i = 0; i < a; ++i) saved.push_back(pop());
                if (ins->op == COPY)
                    saved.push_back(saved.back());
                else
                    std::swap(saved.front(), saved.back());
                for (auto it = saved.rbegin(); it != saved.rend(); ++it) push(it->v, it->rep);
            } else if (
                ins->op == UNARY_NEGATIVE || ins->op == UNARY_INVERT || ins->op == TO_BOOL
                || ins->op == UNARY_NOT
            ) {
                if (reps.empty()) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                const auto               r = reps.back();
                auto                     x = pop();
                prim::val<prim::any_rep> v{};
                if (ins->op == UNARY_NEGATIVE) {
                    if (r == prim::val_rep::i64) {
                        const auto cp = !range_loops.empty() ?
                                            range_entry_cp :
                                            static_cast<uint16_t>(resume_g.cutpoints.size());
                        if (range_loops.empty())
                            add_cutpoint(off, cp, std::span<const StackVal>(&x, 1));
                        v = ssa.emit().unary<int64_t>(
                            prim::unary_kind::neg, {x.v.id}, prim::ovf_policy::deopt_on_ovf, cp
                        );
                    } else if (r == prim::val_rep::f64)
                        v = ssa.emit().unary<double>(prim::unary_kind::neg, {x.v.id});
                    else {
                        out.status = LiftStatus::UnsupportedOpcode;
                        break;
                    }
                    push(v, r);
                } else if (ins->op == UNARY_INVERT) {
                    if (r != prim::val_rep::i64) {
                        out.status = LiftStatus::UnsupportedOpcode;
                        break;
                    }
                    v = ssa.emit().unary<int64_t>(prim::unary_kind::bit_not, {x.v.id});
                    push(v, r);
                } else if (ins->op == TO_BOOL) {
                    if (r == prim::val_rep::bool_)
                        v = x.v;
                    else if (r == prim::val_rep::i64)
                        v = ssa.emit().compare<int64_t>(
                            prim::cmp_pred::ne, {x.v.id}, ssa.emit().constant<int64_t>(0)
                        );
                    else if (r == prim::val_rep::f64)
                        v = ssa.emit().compare<double>(
                            prim::cmp_pred::ne, {x.v.id}, ssa.emit().constant<double>(0.0)
                        );
                    else {
                        out.status = LiftStatus::UnsupportedOpcode;
                        break;
                    }
                    push(v, prim::val_rep::bool_);
                } else {
                    if (r != prim::val_rep::bool_) {
                        out.status = LiftStatus::UnsupportedOpcode;
                        break;
                    }
                    v = ssa.emit().compare<bool>(
                        prim::cmp_pred::eq, {x.v.id}, ssa.emit().constant<bool>(false)
                    );
                    push(v, prim::val_rep::bool_);
                }
            } else if (ins->op == COMPARE_OP) {
                if (reps.size() < 2 || (a >> 5) > 5) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                auto       rhs = pop(), lhs = pop();
                const auto rr = rhs.rep, lr = lhs.rep;
                if (lr != rr
                    || (lr != prim::val_rep::i64 && lr != prim::val_rep::f64
                        && lr != prim::val_rep::bool_)
                    || (lr == prim::val_rep::bool_ && (a >> 5) != 2 && (a >> 5) != 3)) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                const prim::cmp_pred pred[6]
                    = {prim::cmp_pred::lt,
                       prim::cmp_pred::le,
                       prim::cmp_pred::eq,
                       prim::cmp_pred::ne,
                       prim::cmp_pred::gt,
                       prim::cmp_pred::ge};
                prim::val<prim::any_rep> v{};
                if (lr == prim::val_rep::i64)
                    v = ssa.emit().compare<int64_t>(pred[a >> 5], {lhs.v.id}, {rhs.v.id});
                else if (lr == prim::val_rep::f64)
                    v = ssa.emit().compare<double>(pred[a >> 5], {lhs.v.id}, {rhs.v.id});
                else
                    v = ssa.emit().compare<bool>(pred[a >> 5], {lhs.v.id}, {rhs.v.id});
                push(v, prim::val_rep::bool_);
            } else if (ins->op == BINARY_OP) {
                if (reps.size() < 2) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                auto              rhs = pop(), lhs = pop();
                const auto        rr = rhs.rep, lr = lhs.rep;
                prim::binary_kind k{};
                const bool        divmod = a == 2 || a == 15 || a == 6 || a == 19;
                if (lr != rr || (!divmod && !binary_kind_for(a, k))) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                const bool true_div = a == 11 || a == 24;
                if ((lr == prim::val_rep::i64 && true_div)
                    || (lr == prim::val_rep::f64
                        && (divmod || k == prim::binary_kind::bit_and
                            || k == prim::binary_kind::bit_or || k == prim::binary_kind::bit_xor
                            || k == prim::binary_kind::shl || k == prim::binary_kind::shr))) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                const bool range_deopt = !range_loops.empty();
                const auto cp = range_deopt ? range_entry_cp :
                                              static_cast<uint16_t>(resume_g.cutpoints.size());
                prim::val<prim::any_rep> v{};
                const bool               nontrapping = k == prim::binary_kind::bit_and
                                                       || k == prim::binary_kind::bit_or
                                                       || k == prim::binary_kind::bit_xor;
                if (!range_deopt
                    && (divmod || (lr == prim::val_rep::f64 && k == prim::binary_kind::div_ieee)
                        || (lr == prim::val_rep::i64 && !nontrapping))) {
                    const StackVal ops[2] = {lhs, rhs};
                    add_cutpoint(off, cp, ops);
                }
                if (divmod)
                    v = ssa.emit().divmod_floor<int64_t>(
                        (a == 2 || a == 15) ? prim::divmod_kind::floor_div :
                                              prim::divmod_kind::floor_mod,
                        {lhs.v.id},
                        {rhs.v.id},
                        cp
                    );
                else if (lr == prim::val_rep::f64)
                    v = ssa.emit().binary<double>(
                        k,
                        {lhs.v.id},
                        {rhs.v.id},
                        k == prim::binary_kind::div_ieee ? prim::ovf_policy::deopt_on_zero_or_neg :
                                                           prim::ovf_policy::wrap,
                        k == prim::binary_kind::div_ieee ? cp : 0
                    );
                else {
                    const bool bw = k == prim::binary_kind::bit_and
                                    || k == prim::binary_kind::bit_or
                                    || k == prim::binary_kind::bit_xor;
                    v             = ssa.emit().binary<int64_t>(
                        k,
                        {lhs.v.id},
                        {rhs.v.id},
                        bw ? prim::ovf_policy::wrap : prim::ovf_policy::deopt_on_ovf,
                        bw ? 0 : cp
                    );
                }
                push(v, lr);
            }
#ifdef RETURN_CONST
            else if (ins->op == RETURN_CONST) {
                if (!reps.empty() || a >= static_cast<uint32_t>(PyTuple_GET_SIZE(co->co_consts))) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                PyObject*                c = PyTuple_GET_ITEM(co->co_consts, a);
                prim::val<prim::any_rep> value{};
                if (PyLong_CheckExact(c) && !PyBool_Check(c)) {
                    int             overflow = 0;
                    const long long integer  = PyLong_AsLongLongAndOverflow(c, &overflow);
                    if (overflow != 0 || PyErr_Occurred()) {
                        PyErr_Clear();
                        out.status = LiftStatus::UnsupportedOpcode;
                        break;
                    }
                    value = ssa.emit().constant<int64_t>(static_cast<int64_t>(integer));
                } else if (PyFloat_CheckExact(c)) {
                    value = ssa.emit().constant<double>(PyFloat_AS_DOUBLE(c));
                } else if (PyBool_Check(c)) {
                    value = ssa.emit().constant<bool>(c == Py_True);
                } else {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                ssa.emit_return(std::span<const prim::val<prim::any_rep>>(&value, 1));
                terminated = true;
                break;
            }
#endif
            else if (ins->op == RETURN_VALUE) {
                if (reps.size() != 1) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                auto v = pop();
                if (v.rep == prim::val_rep::obj_ref) v.v = ssa.emit().retain_ref({v.v.id});
                ssa.emit_return(std::span<const prim::val<prim::any_rep>>(&v.v, 1));
                terminated = true;
                break;
            } else if (
                ins->op == JUMP_FORWARD || ins->op == JUMP_BACKWARD
                || ins->op == JUMP_BACKWARD_NO_INTERRUPT
            ) {
                const auto target = static_cast<uint32_t>(
                    pc_to_bb[ins->op == JUMP_FORWARD ? ins->next + a : ins->next - a]
                );
                const auto range_loop = std::find_if(
                    range_loops.begin(), range_loops.end(), [&](const range_loop_info& loop) {
                        return loop.back_pc == ins->pc;
                    }
                );
                if (range_loop != range_loops.end()) {
                    if (reps.size() < 2 || reps.back() != prim::val_rep::i64
                        || reps[reps.size() - 2] != prim::val_rep::i64) {
                        out.status = LiftStatus::UnsupportedOpcode;
                        break;
                    }
                    auto stop      = pop();
                    auto induction = pop();
                    auto one       = ssa.emit().constant<int64_t>(1);
                    auto next      = ssa.emit().binary<int64_t>(
                        prim::binary_kind::add, {induction.v.id}, {one.id}
                    );
                    push(next, prim::val_rep::i64);
                    push(stop.v, prim::val_rep::i64);
                } else if (ins->op == JUMP_BACKWARD) {
                    const auto cp = static_cast<uint16_t>(resume_g.cutpoints.size());
                    add_cutpoint(off, cp, {});
                    ssa.emit().safepoint_poll(cp);
                }
                ssa.emit_jump(static_cast<uint32_t>(dense_bb[target]));
                terminated = true;
                break;
            } else if (is_conditional(ins->op)) {
                if (reps.empty() || reps.back() != prim::val_rep::bool_) {
                    out.status = LiftStatus::UnsupportedOpcode;
                    break;
                }
                auto       cond = pop();
                const auto t    = static_cast<uint32_t>(pc_to_bb[ins->next + a]),
                           f    = static_cast<uint32_t>(pc_to_bb[ins->next]);
                if (ins->op == POP_JUMP_IF_FALSE)
                    ssa.emit_branch(
                        {cond.v.id},
                        static_cast<uint32_t>(dense_bb[f]),
                        static_cast<uint32_t>(dense_bb[t])
                    );
                else
                    ssa.emit_branch(
                        {cond.v.id},
                        static_cast<uint32_t>(dense_bb[t]),
                        static_cast<uint32_t>(dense_bb[f])
                    );
                terminated = true;
                break;
            } else {
                out.status = LiftStatus::UnsupportedOpcode;
                break;
            }
        }
        if (out.status != LiftStatus::Ok) break;
        if (!terminated) {
            if (b + 1 < bcount && dense_bb[b + 1] >= 0)
                ssa.emit_jump(static_cast<uint32_t>(dense_bb[b + 1]));
            else
                out.status = LiftStatus::UnsupportedOpcode;
        }
    }
    if (out.status != LiftStatus::Ok) return out;
    if (!ssa.finalize()) {
        out.status = LiftStatus::StackMismatch;
        return out;
    }
    out.opt_g = prim::project_opt_graph(resume_g);
    if (!out.opt_g || !prim::simplify_graph(*out.opt_g, &out.metrics)
        || !prim::sroa_containers(*out.opt_g, &out.metrics)
        || !prim::materialize_ownership(*out.opt_g, is_free_threaded, &out.metrics)) {
        out.status = LiftStatus::ArenaOom;
        return out;
    }
    out.verify = prim::verify_graph(*out.opt_g, &resume_g, is_free_threaded);
    if (!out.verify.ok()) {
        out.status = LiftStatus::VerifyFailed;
        return out;
    }
    out.frozen_resume_g = prim::freeze_prim_graph(resume_g);
    return out;
}
}   // namespace v16::py
