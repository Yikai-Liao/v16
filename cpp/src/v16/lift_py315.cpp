// SPDX-License-Identifier: MIT
#include "lift_py315.hpp"

#include <algorithm>
#include <cstdint>
#include <queue>
#include <vector>

#include <opcode_ids.h>

#include "runtime/island.hpp"

namespace v16::py {
namespace {

using AnyVal = prim::val<prim::any_rep>;

struct StackVal {
    AnyVal        v{};
    prim::val_rep rep = prim::val_rep::obj_ref;
};
struct Decoded {
    uint32_t pc = 0, next = 0, arg = 0;
    uint8_t  op = 0;
};
struct BlockState {
    bool                       reachable = false, seeded = false;
    std::vector<prim::val_rep> locals, stack;
    std::vector<uint8_t>       bound;
};

constexpr uint8_t OP_RANGE_CALL       = 240;
constexpr uint8_t OP_RANGE_FOR_ITER   = 241;
constexpr uint8_t OP_RANGE_STORE_LOAD = 242;
constexpr uint8_t OP_RANGE_STORE      = 243;

bool is_cjump(uint8_t op) noexcept { return op == POP_JUMP_IF_FALSE || op == POP_JUMP_IF_TRUE; }
bool is_bjump(uint8_t op) noexcept {
    return op == JUMP_BACKWARD || op == JUMP_BACKWARD_NO_INTERRUPT;
}
bool is_ret_op(uint8_t op) noexcept {
#ifdef RETURN_CONST
    if (op == RETURN_CONST) return true;
#endif
    return op == RETURN_VALUE;
}
bool is_ld_fast(uint8_t op) noexcept {
    return op == LOAD_FAST || op == LOAD_FAST_CHECK
#ifdef LOAD_FAST_BORROW
           || op == LOAD_FAST_BORROW
#endif
        ;
}
bool is_ld_fast2(uint8_t op) noexcept {
    return op == LOAD_FAST_LOAD_FAST
#ifdef LOAD_FAST_BORROW_LOAD_FAST_BORROW
           || op == LOAD_FAST_BORROW_LOAD_FAST_BORROW
#endif
        ;
}

bool bin_kind_for(uint32_t arg, prim::binary_kind& k) noexcept {
    switch (arg) {
    case 0:
    case 13: return k = prim::binary_kind::add, true;
    case 1:
    case 14: return k = prim::binary_kind::bit_and, true;
    case 3:
    case 16: return k = prim::binary_kind::shl, true;
    case 5:
    case 18: return k = prim::binary_kind::mul, true;
    case 7:
    case 20: return k = prim::binary_kind::bit_or, true;
    case 9:
    case 22: return k = prim::binary_kind::shr, true;
    case 10:
    case 23: return k = prim::binary_kind::sub, true;
    case 11:
    case 24: return k = prim::binary_kind::div_ieee, true;
    case 12:
    case 25: return k = prim::binary_kind::bit_xor, true;
    default: return false;
    }
}

bool check_binop(
    uint32_t a, prim::val_rep lr, prim::val_rep rr, prim::binary_kind& k, bool& dm
) noexcept {
    dm = a == 2 || a == 15 || a == 6 || a == 19;
    if (lr != rr || (lr != prim::val_rep::i64 && lr != prim::val_rep::f64)) return false;
    if (!dm && !bin_kind_for(a, k)) return false;
    const bool tdiv = a == 11 || a == 24;
    const bool bitw = !dm
                      && (k == prim::binary_kind::bit_and || k == prim::binary_kind::bit_or
                          || k == prim::binary_kind::bit_xor || k == prim::binary_kind::shl
                          || k == prim::binary_kind::shr);
    return !(lr == prim::val_rep::i64 && tdiv) && !(lr == prim::val_rep::f64 && (dm || bitw));
}

bool rewrite_range_loops(
    PyFunctionObject*      fn,
    PyCodeObject*          co,
    uint32_t               clen,
    std::vector<Decoded>&  code,
    std::vector<uint32_t>& backs
) noexcept {
    bool      watched = false;
    PyObject* rname   = PyUnicode_InternFromString("range");
    if (!rname) PyErr_Clear();
    for (size_t i = 3; rname && i + 1 < code.size(); ++i) {
        const uint32_t na = code[i - 2].arg;
        if (code[i].op != FOR_ITER || code[i - 1].op != GET_ITER || code[i - 2].op != CALL
            || (na != 1 && na != 2))
            continue;
        const bool   pk  = na == 2 && is_ld_fast2(code[i - 3].op);
        const size_t pfx = pk ? 4 : size_t(na + 3);
        if (i < pfx || code[i - pfx].op != LOAD_GLOBAL) continue;
        const uint32_t nidx = code[i - pfx].arg >> 1;
        if (nidx >= uint32_t(PyTuple_GET_SIZE(co->co_names))
            || PyUnicode_Compare(PyTuple_GET_ITEM(co->co_names, nidx), rname) != 0)
            continue;
        bool ok = pk;
        for (uint32_t j = 0; !pk && j < na; ++j) {
            const uint8_t aop = code[i - pfx + 1 + j].op;
            ok                = (j == 0 ? true : ok) && (aop == LOAD_SMALL_INT || is_ld_fast(aop));
        }
        if (!ok || !fn->func_globals || !PyDict_CheckExact(fn->func_globals) || !fn->func_builtins
            || !PyDict_CheckExact(fn->func_builtins))
            continue;
        if (PyDict_GetItemWithError(fn->func_globals, rname) || PyErr_Occurred()) {
            PyErr_Clear();
            continue;
        }
        if (PyDict_GetItemWithError(fn->func_builtins, rname)
            != reinterpret_cast<PyObject*>(&PyRange_Type))
            continue;
        if (code[i + 1].op != STORE_FAST_LOAD_FAST && code[i + 1].op != STORE_FAST) continue;
        uint32_t back = 0;
        for (size_t j = i + 1; j < code.size(); ++j)
            if (is_bjump(code[j].op) && code[j].next >= code[j].arg
                && code[j].next - code[j].arg == code[i].pc) {
                back = code[j].pc;
                break;
            }
        if (!back || code[i].next + code[i].arg >= clen) continue;
        backs.push_back(back);
        code[i - pfx].op = code[i - 1].op = NOP;
        code[i - 2].op                    = OP_RANGE_CALL;
        code[i].op                        = OP_RANGE_FOR_ITER;
        code[i + 1].op
            = code[i + 1].op == STORE_FAST_LOAD_FAST ? OP_RANGE_STORE_LOAD : OP_RANGE_STORE;
        watched = true;
    }
    Py_XDECREF(rname);
    return watched;
}

struct Lifter {
    PyCodeObject*                co = nullptr;
    substrate::compile_arena&    arena;
    prim::prim_graph&            resume_g;
    prim::slot_ssa_builder&      ssa;
    const std::vector<int32_t>&  pc_to_bb;
    const std::vector<int32_t>&  dense_bb;
    const std::vector<uint32_t>& range_backs;
    uint16_t                     nlocals = 0, range_cp = UINT16_MAX;
    uint32_t                     bb32 = 0;
    bool                         emit = false, term = false;

    prim::graph_builder& gb() noexcept { return ssa.emit(); }
    uint32_t bb_at(uint32_t pc) const noexcept { return uint32_t(dense_bb[size_t(pc_to_bb[pc])]); }
    void     push(BlockState& st, AnyVal v, prim::val_rep r) {
        if (emit) ssa.push_eval(bb32, v);
        st.stack.push_back(r);
    }
    StackVal pop(BlockState& st) {
        const auto r = st.stack.back();
        st.stack.pop_back();
        return {emit ? ssa.pop_eval(bb32) : AnyVal{}, r};
    }
    AnyVal rd_loc(const BlockState& st, uint32_t sl) {
        return emit ? ssa.read_local(bb32, uint16_t(sl), st.locals[sl]) : AnyVal{};
    }
    void wr_loc(BlockState& st, uint32_t sl, StackVal v) {
        st.locals[sl] = v.rep, st.bound[sl] = 1;
        if (emit) ssa.write_local(bb32, uint16_t(sl), v.v);
    }
    bool push_loc(BlockState& st, uint32_t sl) {
        if (sl >= nlocals || !st.bound[sl]) return false;
        return push(st, rd_loc(st, sl), st.locals[sl]), true;
    }

    bool load_const(uint32_t idx, StackVal& out) {
        if (idx >= uint32_t(PyTuple_GET_SIZE(co->co_consts))) return false;
        PyObject*  c = PyTuple_GET_ITEM(co->co_consts, idx);
        const auto r = PyBool_Check(c)       ? prim::val_rep::bool_ :
                       PyLong_CheckExact(c)  ? prim::val_rep::i64 :
                       PyFloat_CheckExact(c) ? prim::val_rep::f64 :
                                               prim::val_rep::void_;
        if (r == prim::val_rep::void_) return false;
        if (!emit) return out = {{}, r}, true;
        if (r == prim::val_rep::i64) {
            int             ovf = 0;
            const long long iv  = PyLong_AsLongLongAndOverflow(c, &ovf);
            if (ovf || PyErr_Occurred()) return PyErr_Clear(), false;
            out = {gb().constant<int64_t>(int64_t(iv)), r};
        } else if (r == prim::val_rep::f64) {
            out = {gb().constant<double>(PyFloat_AS_DOUBLE(c)), r};
        } else {
            out = {gb().constant<bool>(c == Py_True), r};
        }
        return true;
    }

    bool add_cp(BlockState& st, uint32_t off, uint16_t cp_id, std::span<const StackVal> extra) {
        substrate::arena_vec<prim::slot_binding> binds(arena);
        for (uint16_t sl = 0; sl < nlocals; ++sl)
            if (st.bound[sl] && !binds.push_back({rd_loc(st, sl).id, sl, st.locals[sl]}))
                return false;
        std::vector<StackVal> live(st.stack.size());
        for (size_t i = live.size(); i-- > 0;) live[i] = pop(st);
        for (const auto& it : live) push(st, it.v, it.rep);
        uint32_t tmp  = nlocals;
        auto     btmp = [&](const StackVal& it) {
            for (const auto& bd : binds)
                if (bd.ssa_val_id == it.v.id) return true;
            return tmp < V16_MAX_LOCALS && binds.push_back({it.v.id, uint16_t(tmp++), it.rep});
        };
        for (const auto& it : live)
            if (!btmp(it)) return false;
        for (const auto& it : extra)
            if (!btmp(it)) return false;
        prim::cutpoint_desc cp{};
        cp.cutpoint_id     = cp_id;
        cp.resume_prim_pc  = uint32_t(resume_g.nodes.size());
        cp.resume_ev_idx   = uint32_t(resume_g.local_events.size());
        cp.bc_offset       = off;
        cp.slot_count      = uint16_t(binds.size());
        cp.slot_map_offset = prim::encode_slot_map(resume_g, binds);
        return resume_g.cutpoints.push_back(cp);
    }

    bool alloc_cp(BlockState& st, uint32_t off, std::span<const StackVal> extra, uint16_t& out) {
        if (!range_backs.empty()) return out = range_cp, true;
        out = uint16_t(resume_g.cutpoints.size());
        return add_cp(st, off, out, extra);
    }

    bool step_binop(uint32_t a, uint32_t off, BlockState& st) {
        if (st.stack.size() < 2u) return false;
        const auto        rhs = pop(st), lhs = pop(st);
        prim::binary_kind k{};
        bool              dm = false;
        if (!check_binop(a, lhs.rep, rhs.rep, k, dm)) return false;
        AnyVal v{};
        if (emit) {
            const bool bw   = !dm
                              && (k == prim::binary_kind::bit_and || k == prim::binary_kind::bit_or
                                  || k == prim::binary_kind::bit_xor);
            const bool trap = dm
                              || (lhs.rep == prim::val_rep::f64 && k == prim::binary_kind::div_ieee)
                              || (lhs.rep == prim::val_rep::i64 && !bw);
            uint16_t   cp   = 0;
            const StackVal ops[2] = {lhs, rhs};
            if (trap && !alloc_cp(st, off, ops, cp)) return false;
            if (dm) {
                const auto dk = (a == 2u || a == 15u) ? prim::divmod_kind::floor_div :
                                                        prim::divmod_kind::floor_mod;
                v             = gb().divmod_floor<int64_t>(dk, {lhs.v.id}, {rhs.v.id}, cp);
            } else if (lhs.rep == prim::val_rep::f64) {
                const auto pol
                    = trap ? prim::ovf_policy::deopt_on_zero_or_neg : prim::ovf_policy::wrap;
                v = gb().binary<double>(k, {lhs.v.id}, {rhs.v.id}, pol, trap ? cp : 0);
            } else {
                const auto pol = bw ? prim::ovf_policy::wrap : prim::ovf_policy::deopt_on_ovf;
                v              = gb().binary<int64_t>(k, {lhs.v.id}, {rhs.v.id}, pol, bw ? 0 : cp);
            }
        }
        return push(st, v, lhs.rep), true;
    }

    /// Execute abstract type transfer (emit=false) or SSA IR emission (emit=true) for ins.
    bool step(const Decoded& ins, BlockState& st) {
        const uint32_t a = ins.arg, off = ins.pc * 2u;
        if (emit) {
            const int32_t ln = PyCode_Addr2Line(co, int(off));
            ssa.set_loc(off, ln), gb().set_loc(off, ln);
            if (bb32 == 0u && !range_backs.empty() && range_cp == UINT16_MAX) {
                range_cp = uint16_t(resume_g.cutpoints.size());
                if (!add_cp(st, 0u, range_cp, {})) return false;
            }
        }
        if (is_ld_fast(ins.op)) return push_loc(st, a);
        if (is_ld_fast2(ins.op)) return push_loc(st, (a >> 4) & 15u) && push_loc(st, a & 15u);

        switch (ins.op) {
        case RESUME:
        case NOP:
        case NOT_TAKEN:
        case EXTENDED_ARG:
        case END_FOR: return true;
        case LOAD_SMALL_INT:
            push(
                st,
                emit ? AnyVal{gb().constant<int64_t>(int64_t(a)).id} : AnyVal{},
                prim::val_rep::i64
            );
            return true;
        case LOAD_CONST: {
            StackVal sv{};
            return load_const(a, sv) && (push(st, sv.v, sv.rep), true);
        }
        case STORE_FAST:
            if (a >= nlocals || st.stack.empty()) return false;
            return wr_loc(st, a, pop(st)), true;
        case STORE_FAST_STORE_FAST: {
            const uint32_t x = (a >> 4) & 15u, y = a & 15u;
            if (x >= nlocals || y >= nlocals || st.stack.size() < 2u) return false;
            const auto vy = pop(st), vx = pop(st);
            return wr_loc(st, x, vx), wr_loc(st, y, vy), true;
        }
        case STORE_FAST_LOAD_FAST: {
            const uint32_t s = (a >> 4) & 15u, l = a & 15u;
            if (s >= nlocals || st.stack.empty()) return false;
            wr_loc(st, s, pop(st));
            return push_loc(st, l);
        }
        case POP_TOP: return !st.stack.empty() && (pop(st), true);
        case POP_ITER: return st.stack.size() >= 2u && (pop(st), pop(st), true);
        case COPY:
        case SWAP: {
            if (a == 0u || a > st.stack.size() || (ins.op == SWAP && a < 2u)) return false;
            if (!emit) {
                if (ins.op == COPY)
                    st.stack.push_back(st.stack[st.stack.size() - a]);
                else
                    std::swap(st.stack.back(), st.stack[st.stack.size() - a]);
                return true;
            }
            std::vector<StackVal> sv(a);
            for (uint32_t i = 0; i < a; ++i) sv[i] = pop(st);
            if (ins.op == COPY)
                sv.push_back(sv.back());
            else
                std::swap(sv.front(), sv.back());
            for (auto it = sv.rbegin(); it != sv.rend(); ++it) push(st, it->v, it->rep);
            return true;
        }
        case OP_RANGE_CALL: {
            if ((a != 1u && a != 2u) || st.stack.size() < a) return false;
            const auto stop  = pop(st);
            const auto start = a == 2u ? pop(st) :
                                         StackVal{
                                             emit ? AnyVal{gb().constant<int64_t>(0).id} : AnyVal{},
                                             prim::val_rep::i64
                                         };
            if (start.rep != prim::val_rep::i64 || stop.rep != prim::val_rep::i64) return false;
            return push(st, start.v, prim::val_rep::i64), push(st, stop.v, prim::val_rep::i64),
                   true;
        }
        case OP_RANGE_FOR_ITER: {
            const size_t n = st.stack.size();
            if (n < 2u || st.stack[n - 1] != prim::val_rep::i64
                || st.stack[n - 2] != prim::val_rep::i64)
                return false;
            if (emit) {
                const auto stop = pop(st), cur = pop(st);
                const auto c = gb().compare<int64_t>(prim::cmp_pred::lt, {cur.v.id}, {stop.v.id});
                push(st, cur.v, prim::val_rep::i64), push(st, stop.v, prim::val_rep::i64);
                ssa.emit_branch(c, bb_at(ins.next), bb_at(ins.next + a));
                term = true;
            }
            return true;
        }
        case OP_RANGE_STORE:
        case OP_RANGE_STORE_LOAD: {
            const uint32_t s = ins.op == OP_RANGE_STORE ? a : ((a >> 4) & 15u), l = a & 15u;
            const size_t   n = st.stack.size();
            if (s >= nlocals || n < 2u || st.stack[n - 1] != prim::val_rep::i64
                || st.stack[n - 2] != prim::val_rep::i64)
                return false;
            const auto stop = pop(st), ind = pop(st);
            push(st, ind.v, prim::val_rep::i64), push(st, stop.v, prim::val_rep::i64);
            wr_loc(st, s, ind);
            return ins.op != OP_RANGE_STORE_LOAD || push_loc(st, l);
        }
        case UNARY_NEGATIVE: {
            if (st.stack.empty()) return false;
            const auto x = pop(st);
            if (x.rep != prim::val_rep::i64 && x.rep != prim::val_rep::f64) return false;
            AnyVal v{};
            if (emit) {
                if (x.rep == prim::val_rep::i64) {
                    uint16_t cp = 0;
                    if (!alloc_cp(st, off, {&x, 1u}, cp)) return false;
                    v = gb().unary<int64_t>(
                        prim::unary_kind::neg, {x.v.id}, prim::ovf_policy::deopt_on_ovf, cp
                    );
                } else {
                    v = gb().unary<double>(prim::unary_kind::neg, {x.v.id});
                }
            }
            return push(st, v, x.rep), true;
        }
        case UNARY_INVERT: {
            if (st.stack.empty()) return false;
            const auto x = pop(st);
            if (x.rep != prim::val_rep::i64) return false;
            push(
                st,
                emit ? AnyVal{gb().unary<int64_t>(prim::unary_kind::bit_not, {x.v.id}).id} :
                       AnyVal{},
                x.rep
            );
            return true;
        }
        case TO_BOOL:
        case UNARY_NOT: {
            if (st.stack.empty()) return false;
            const auto x = pop(st);
            if (ins.op == UNARY_NOT && x.rep != prim::val_rep::bool_) return false;
            if (x.rep != prim::val_rep::i64 && x.rep != prim::val_rep::f64
                && x.rep != prim::val_rep::bool_)
                return false;
            auto v = x.v;
            if (emit) {
                if (ins.op == UNARY_NOT)
                    v = gb().compare<bool>(
                        prim::cmp_pred::eq, {x.v.id}, gb().constant<bool>(false)
                    );
                else if (x.rep == prim::val_rep::i64)
                    v = gb().compare<int64_t>(
                        prim::cmp_pred::ne, {x.v.id}, gb().constant<int64_t>(0)
                    );
                else if (x.rep == prim::val_rep::f64)
                    v = gb().compare<double>(
                        prim::cmp_pred::ne, {x.v.id}, gb().constant<double>(0.0)
                    );
            }
            return push(st, v, prim::val_rep::bool_), true;
        }
        case COMPARE_OP: {
            if (st.stack.size() < 2u || (a >> 5) > 5u) return false;
            const auto rhs = pop(st), lhs = pop(st);
            if (lhs.rep != rhs.rep) return false;
            if (lhs.rep != prim::val_rep::i64 && lhs.rep != prim::val_rep::f64
                && lhs.rep != prim::val_rep::bool_)
                return false;
            if (lhs.rep == prim::val_rep::bool_ && (a >> 5) != 2u && (a >> 5) != 3u) return false;
            AnyVal v{};
            if (emit) {
                static constexpr prim::cmp_pred kP[6]
                    = {prim::cmp_pred::lt,
                       prim::cmp_pred::le,
                       prim::cmp_pred::eq,
                       prim::cmp_pred::ne,
                       prim::cmp_pred::gt,
                       prim::cmp_pred::ge};
                const auto pr = kP[a >> 5];
                v             = lhs.rep == prim::val_rep::i64 ?
                                    AnyVal{gb().compare<int64_t>(pr, {lhs.v.id}, {rhs.v.id}).id} :
                                lhs.rep == prim::val_rep::f64 ?
                                    AnyVal{gb().compare<double>(pr, {lhs.v.id}, {rhs.v.id}).id} :
                                    AnyVal{gb().compare<bool>(pr, {lhs.v.id}, {rhs.v.id}).id};
            }
            return push(st, v, prim::val_rep::bool_), true;
        }
        case BINARY_OP: return step_binop(a, off, st);
#ifdef RETURN_CONST
        case RETURN_CONST: {
            if (!st.stack.empty()) return false;
            StackVal sv{};
            if (!load_const(a, sv)) return false;
            if (emit) ssa.emit_return({&sv.v, 1u}), term = true;
            return true;
        }
#endif
        case RETURN_VALUE: {
            if (st.stack.size() != 1u) return false;
            auto v = pop(st);
            if (emit) {
                if (v.rep == prim::val_rep::obj_ref) v.v = gb().retain_ref({v.v.id});
                ssa.emit_return({&v.v, 1u}), term = true;
            }
            return true;
        }
        case JUMP_FORWARD:
        case JUMP_BACKWARD:
        case JUMP_BACKWARD_NO_INTERRUPT: {
            if (!emit) return true;
            const uint32_t tgt = ins.op == JUMP_FORWARD ? (ins.next + a) : (ins.next - a);
            if (std::find(range_backs.begin(), range_backs.end(), ins.pc) != range_backs.end()) {
                const auto stop = pop(st), ind = pop(st);
                const auto nxt = gb().binary<int64_t>(
                    prim::binary_kind::add, {ind.v.id}, gb().constant<int64_t>(1)
                );
                push(st, nxt, prim::val_rep::i64), push(st, stop.v, prim::val_rep::i64);
            } else if (ins.op == JUMP_BACKWARD) {
                const auto cp = uint16_t(resume_g.cutpoints.size());
                if (!add_cp(st, off, cp, {})) return false;
                gb().safepoint_poll(cp);
            }
            return ssa.emit_jump(bb_at(tgt)), term = true;
        }
        case POP_JUMP_IF_FALSE:
        case POP_JUMP_IF_TRUE: {
            if (st.stack.empty()) return false;
            const auto cond = pop(st);
            if (cond.rep != prim::val_rep::bool_) return false;
            if (emit) {
                const uint32_t t = bb_at(ins.next + a), f = bb_at(ins.next);
                ssa.emit_branch(
                    {cond.v.id},
                    ins.op == POP_JUMP_IF_FALSE ? f : t,
                    ins.op == POP_JUMP_IF_FALSE ? t : f
                );
                term = true;
            }
            return true;
        }
        default: return false;
        }
    }
};

}   // namespace

/// Lift supported CPython 3.15 scalar/branch/loop wordcode into verified PrimIR graphs.
LiftOutput lift_py315_to_prim(
    PyFunctionObject* fn, RepSpan param_reps, bool is_free_threaded, substrate::compile_arena& arena
) noexcept {
    LiftOutput out{};
    auto       fail = [&](LiftStatus s) noexcept { return out.status = s, out; };
    if (!fn || !PyFunction_Check(reinterpret_cast<PyObject*>(fn)))
        return fail(LiftStatus::UnsupportedCodeFlags);
    PyObject* cobj = PyFunction_GetCode(reinterpret_cast<PyObject*>(fn));
    if (!cobj || !PyCode_Check(cobj)) return fail(LiftStatus::UnsupportedCodeFlags);
    auto*         co = reinterpret_cast<PyCodeObject*>(cobj);
    constexpr int kBad
        = CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR | CO_VARARGS | CO_VARKEYWORDS;
    if ((co->co_flags & kBad) || co->co_kwonlyargcount || co->co_ncellvars || co->co_nfreevars
        || param_reps.size() != size_t(co->co_argcount))
        return fail(LiftStatus::UnsupportedCodeFlags);
    for (auto r : param_reps)
        if (r != prim::val_rep::i64 && r != prim::val_rep::f64 && r != prim::val_rep::bool_
            && r != prim::val_rep::obj_ref)
            return fail(LiftStatus::UnsupportedCodeFlags);

    Py_ssize_t  clen  = 0;
    const auto* units = island::direct_code_units(co, clen);
    if (!units || clen <= 0) return fail(LiftStatus::UnsupportedCodeFlags);

    std::vector<Decoded>  code;
    std::vector<uint8_t>  starts(size_t(clen), 0);
    std::vector<uint32_t> leaders{0};
    for (Py_ssize_t pc = 0; pc < clen;) {
        const auto cur = uint32_t(pc);
        uint32_t   ext = 0;
        while (pc < clen && island::base_opcode(uint8_t(units[pc] & 0xffu)) == EXTENDED_ARG)
            ext = (ext << 8) | uint8_t(units[pc++] >> 8);
        if (pc >= clen) return fail(LiftStatus::UnsupportedOpcode);
        const uint8_t  raw = uint8_t(units[pc] & 0xffu), op = island::base_opcode(raw);
        const uint32_t arg  = (ext << 8) | uint8_t(units[pc] >> 8);
        const uint32_t next = uint32_t(pc + 1 + island::inline_cache_units(raw));
        starts[cur] = starts[size_t(pc)] = 1;
        code.push_back({cur, next, arg, op});
        if (op == JUMP_FORWARD || is_cjump(op) || op == FOR_ITER || is_bjump(op)) {
            const uint32_t tgt = is_bjump(op) ? next - arg : next + arg;
            if ((is_bjump(op) && arg > next) || tgt >= uint32_t(clen))
                return fail(LiftStatus::UnsupportedOpcode);
            leaders.push_back(tgt);
            if (next < uint32_t(clen)) leaders.push_back(next);
        } else if (is_ret_op(op) && next < uint32_t(clen)) {
            leaders.push_back(next);
        }
        pc = next;
    }

    std::vector<uint32_t> range_backs;
    out.watched_builtins = rewrite_range_loops(fn, co, uint32_t(clen), code, range_backs);

    std::sort(leaders.begin(), leaders.end());
    leaders.erase(std::unique(leaders.begin(), leaders.end()), leaders.end());
    for (uint32_t p : leaders)
        if (p >= uint32_t(clen) || !starts[p]) return fail(LiftStatus::UnsupportedOpcode);

    const size_t         bcount = leaders.size();
    std::vector<int32_t> pc_to_bb(size_t(clen), -1), dense_bb(bcount, -1);
    for (size_t b = 0; b < bcount; ++b) pc_to_bb[leaders[b]] = int32_t(b);
    std::vector<std::vector<const Decoded*>> blocks(bcount);
    for (const auto& ins : code)
        blocks[size_t(
                   std::upper_bound(leaders.begin(), leaders.end(), ins.pc) - leaders.begin() - 1
               )]
            .push_back(&ins);

    const auto              nlocals = uint16_t(co->co_nlocals);
    std::vector<BlockState> states(bcount);
    for (auto& s : states)
        s.locals.assign(nlocals, prim::val_rep::obj_ref), s.bound.assign(nlocals, 0);
    states[0].reachable = states[0].seeded = true;
    for (Py_ssize_t i = 0; i < co->co_argcount; ++i)
        states[0].locals[size_t(i)] = param_reps[size_t(i)], states[0].bound[size_t(i)] = 1;

    prim::prim_graph       resume_g(arena, nlocals);
    prim::slot_ssa_builder ssa(resume_g, nlocals, uint16_t(co->co_stacksize + 16));
    Lifter                 lf{co, arena, resume_g, ssa, pc_to_bb, dense_bb, range_backs, nlocals};

    auto merge = [&](size_t dst, const BlockState& src) {
        auto& d = states[dst];
        if (!d.seeded) return d = src, d.seeded = d.reachable = true;
        if (d.stack != src.stack) return out.status = LiftStatus::StackMismatch, false;
        bool chg = !d.reachable;
        for (size_t i = 0; i < nlocals; ++i) {
            if (d.bound[i] && src.bound[i] && d.locals[i] != src.locals[i])
                return out.status = LiftStatus::UnsupportedOpcode, false;
            const uint8_t same = (d.bound[i] && src.bound[i]) ? 1u : 0u;
            if (d.bound[i] != same) d.bound[i] = same, chg = true;
        }
        return d.reachable = true, chg;
    };

    std::queue<size_t> work;
    work.push(0);
    while (!work.empty() && out.status == LiftStatus::Ok) {
        const size_t b = work.front();
        work.pop();
        BlockState cur = states[b];
        for (const Decoded* ins : blocks[b])
            if (!lf.step(*ins, cur)) {
                out.offending_opcode = ins->op, out.offending_bc_offset = ins->pc * 2u;
                return fail(LiftStatus::UnsupportedOpcode);
            }
        if (blocks[b].empty()) continue;
        const Decoded* last = blocks[b].back();
        auto           edge = [&](size_t s) {
            if (s < bcount && merge(s, cur)) work.push(s);
        };
        if (is_cjump(last->op) || last->op == OP_RANGE_FOR_ITER) {
            edge(size_t(pc_to_bb[last->next + last->arg]));
            edge(size_t(pc_to_bb[last->next]));
        } else if (last->op == JUMP_FORWARD) {
            edge(size_t(pc_to_bb[last->next + last->arg]));
        } else if (is_bjump(last->op)) {
            edge(size_t(pc_to_bb[last->next - last->arg]));
        } else if (!is_ret_op(last->op) && b + 1 < bcount) {
            edge(b + 1);
        }
    }
    if (out.status != LiftStatus::Ok) return out;

    for (Py_ssize_t i = 0; i < co->co_argcount; ++i)
        (void)ssa.bind_entry_param(uint16_t(i), param_reps[size_t(i)]);

    std::vector<size_t> reach;
    for (size_t b = 0; b < bcount; ++b)
        if (states[b].reachable) dense_bb[b] = int32_t(reach.size()), reach.push_back(b);

    lf.emit = true;
    for (size_t cb = 0; cb < reach.size(); ++cb) {
        const size_t b = reach[cb];
        lf.bb32 = uint32_t(cb), lf.term = false;
        ssa.set_entry_eval_depth(lf.bb32, uint16_t(states[b].stack.size()));
        ssa.begin_block(lf.bb32);
        for (const Decoded* ins : blocks[b]) {
            if (!lf.step(*ins, states[b])) return fail(LiftStatus::UnsupportedOpcode);
            if (lf.term) break;
        }
        if (!lf.term) {
            if (b + 1 < bcount && dense_bb[b + 1] >= 0)
                ssa.emit_jump(uint32_t(dense_bb[b + 1]));
            else
                return fail(LiftStatus::UnsupportedOpcode);
        }
    }
    if (!ssa.finalize()) return fail(LiftStatus::StackMismatch);
    out.opt_g = prim::project_opt_graph(resume_g);
    if (!out.opt_g || !prim::simplify_graph(*out.opt_g, &out.metrics)
        || !prim::sroa_containers(*out.opt_g, &out.metrics)
        || !prim::materialize_ownership(*out.opt_g, is_free_threaded, &out.metrics))
        return fail(LiftStatus::ArenaOom);
    out.verify = prim::verify_graph(*out.opt_g, &resume_g, is_free_threaded);
    if (!out.verify.ok()) return fail(LiftStatus::VerifyFailed);
    out.frozen_resume_g = prim::freeze_prim_graph(resume_g);
    return out;
}

}   // namespace v16::py
