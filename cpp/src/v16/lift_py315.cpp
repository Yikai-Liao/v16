// SPDX-License-Identifier: MIT
#include "lift_py315.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <queue>
#include <vector>

#include "registry.hpp"
#include "runtime/island.hpp"
#include "substrate/prim/scalar_eval.hpp"

#include <opcode_ids.h>

namespace v16::py {
namespace {

struct StdlibIntrinsics {
    const PyModuleDef* math_def{nullptr};
    const PyModuleDef* builtins_def{nullptr};
    PyCFunction        builtin_abs{nullptr};
    const PyMethodDef* builtin_abs_ml{nullptr};
    PyCFunction        functions[12]{};
    const PyMethodDef* method_defs[12]{};
};

StdlibIntrinsics stdlib_intrinsics() noexcept {
    static PyMutex          mu{};
    static bool             ready = false;
    static StdlibIntrinsics tbl{};
    PyMutex_Lock(&mu);
    if (!ready) {
        PyObject* builtins = PyImport_ImportModule("builtins");
        if (builtins && PyModule_CheckExact(builtins)) {
            const PyModuleDef* bdef = PyModule_GetDef(builtins);
            if (bdef != nullptr && bdef->m_name != nullptr
                && std::string_view(bdef->m_name) == "builtins") {
                tbl.builtins_def    = bdef;
                PyObject* candidate = PyObject_GetAttrString(builtins, "abs");
                if (candidate && Py_IS_TYPE(candidate, &PyCFunction_Type)) {
                    auto* ml = reinterpret_cast<PyCFunctionObject*>(candidate)->m_ml;
                    if (ml && ml->ml_name && std::string_view(ml->ml_name) == "abs"
                        && PyCFunction_GET_FLAGS(candidate) == METH_O
                        && PyCFunction_GET_SELF(candidate) == builtins) {
                        tbl.builtin_abs_ml = ml;
                        tbl.builtin_abs    = PyCFunction_GET_FUNCTION(candidate);
                    }
                }
                Py_XDECREF(candidate);
            }
        }
        Py_XDECREF(builtins);
        PyErr_Clear();
        PyObject* math = PyImport_ImportModule("math");
        if (math && PyModule_CheckExact(math)) {
            static constexpr const char* names[]
                = {"sqrt",
                   "sin",
                   "cos",
                   "tan",
                   "exp",
                   "log",
                   "fabs",
                   "floor",
                   "ceil",
                   "hypot",
                   "copysign"};
            const PyModuleDef* mdef = PyModule_GetDef(math);
            if (mdef != nullptr && mdef->m_name != nullptr
                && std::string_view(mdef->m_name) == "math") {
                tbl.math_def = mdef;
                for (unsigned i = 1; i < 12u; ++i) {
                    PyObject* candidate = PyObject_GetAttrString(math, names[i - 1]);
                    const int flags     = i == 6 || i >= 10 ? METH_FASTCALL : METH_O;
                    if (candidate && Py_IS_TYPE(candidate, &PyCFunction_Type)) {
                        auto* ml = reinterpret_cast<PyCFunctionObject*>(candidate)->m_ml;
                        if (ml && ml->ml_name && std::string_view(ml->ml_name) == names[i - 1]
                            && PyCFunction_GET_SELF(candidate) == math
                            && PyCFunction_GET_FLAGS(candidate) == flags) {
                            tbl.method_defs[i] = ml;
                            tbl.functions[i]   = PyCFunction_GET_FUNCTION(candidate);
                        }
                    }
                    Py_XDECREF(candidate);
                    PyErr_Clear();
                }
            }
        }
        Py_XDECREF(math);
        PyErr_Clear();
        ready = true;
    }
    // Copy while locked so a retry cannot race with a reader of partial initialization.
    const auto result = tbl;
    PyMutex_Unlock(&mu);
    return result;
}

bool is_stdlib_math(PyObject* obj, const StdlibIntrinsics& intr) noexcept {
    return obj != nullptr && PyModule_CheckExact(obj) && intr.math_def != nullptr
           && PyModule_GetDef(obj) == intr.math_def;
}

using AnyVal = prim::val<prim::any_rep>;
using R      = prim::val_rep;
using B      = prim::binary_kind;
using P      = prim::ovf_policy;

struct StackVal {
    AnyVal v{};
    R      rep = R::obj_ref;
};
struct Decoded {
    uint32_t pc = 0, next = 0, arg = 0, origin = UINT32_MAX, source_next = 0;
    uint8_t  op = 0;
};
struct BlockState {
    bool           seeded = false;
    std::vector<R> locals, stack;
};

constexpr uint8_t OP_RANGE_CALL = 240, OP_RANGE_FOR_ITER = 241;
constexpr uint8_t OP_RANGE_STORE_LOAD = 242, OP_RANGE_STORE = 243, OP_TUPLE_RETURN = 244;

bool is_cjump(uint8_t op) noexcept { return op == POP_JUMP_IF_FALSE || op == POP_JUMP_IF_TRUE; }
bool is_bjump(uint8_t op) noexcept {
    return op == JUMP_BACKWARD || op == JUMP_BACKWARD_NO_INTERRUPT;
}
bool is_ret_op(uint8_t op) noexcept { return op == RETURN_VALUE || op == OP_TUPLE_RETURN; }
bool is_ld_fast(uint8_t op) noexcept {
    return op == LOAD_FAST || op == LOAD_FAST_CHECK || op == LOAD_FAST_BORROW;
}
bool is_ld_fast2(uint8_t op) noexcept {
    return op == LOAD_FAST_LOAD_FAST || op == LOAD_FAST_BORROW_LOAD_FAST_BORROW;
}

bool inline_pure_global_calls(
    PyFunctionObject* fn, PyCodeObject* co, std::vector<Decoded>& code
) noexcept {
    auto* caller_meta = lookup_fn_meta(fn);
    if (!caller_meta) return false;
    bool changed = false;
    for (size_t i = 0; i < code.size(); ++i) {
        if (code[i].op != CALL || code[i].arg == 0 || code[i].arg > 4) continue;
        const size_t argc = code[i].arg;
        if (i < argc + 1u) continue;
        size_t     callee_pos = i - argc - 1u;
        const bool has_null   = callee_pos > 0 && code[callee_pos - 1u].op == PUSH_NULL;
        if (has_null) --callee_pos;
        if (code[callee_pos].op != LOAD_GLOBAL) continue;
        const auto name_idx = code[callee_pos].arg >> 1;
        if (name_idx >= uint32_t(PyTuple_GET_SIZE(co->co_names))) continue;
        if (callee_pos + argc >= i) continue;
        PyObject* key        = PyTuple_GET_ITEM(co->co_names, name_idx);
        PyObject* callee_obj = nullptr;
        if (!fn->func_globals || !PyDict_CheckExact(fn->func_globals)
            || PyDict_GetItemRef(fn->func_globals, key, &callee_obj) != 1 || !callee_obj
            || !PyFunction_Check(callee_obj)) {
            Py_XDECREF(callee_obj);
            continue;
        }
        auto*     callee = reinterpret_cast<PyFunctionObject*>(callee_obj);
        PyObject* cobj   = PyFunction_GetCode(reinterpret_cast<PyObject*>(callee));
        auto* cco = cobj && PyCode_Check(cobj) ? reinterpret_cast<PyCodeObject*>(cobj) : nullptr;
        constexpr int kBad = CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR
                             | CO_ITERABLE_COROUTINE | CO_VARARGS | CO_VARKEYWORDS;
        const bool    structural
            = callee != fn && callee->func_closure == nullptr && callee->func_defaults == nullptr
              && callee->func_kwdefaults == nullptr && cco != nullptr && (cco->co_flags & kBad) == 0
              && cco->co_kwonlyargcount == 0 && cco->co_argcount == Py_ssize_t(argc);
        if (!structural || !subscribe_function_watch(callee, caller_meta)) {
            Py_DECREF(cobj);
            Py_DECREF(callee_obj);
            continue;
        }
        Py_ssize_t           c_len = 0;
        const auto*          units = island::direct_code_units(cco, c_len);
        std::vector<Decoded> body;
        bool                 valid = units != nullptr;
        for (Py_ssize_t pc = 0; valid && pc < c_len;) {
            const uint32_t start = uint32_t(pc);
            uint32_t       ext   = 0;
            while (pc < c_len && island::base_opcode(uint8_t(units[pc] & 0xffu)) == EXTENDED_ARG)
                ext = (ext << 8) | uint8_t(units[pc++] >> 8);
            if (pc >= c_len) {
                valid = false;
                break;
            }
            const uint8_t  raw = uint8_t(units[pc] & 0xffu), op = island::base_opcode(raw);
            const uint32_t arg  = (ext << 8) | uint8_t(units[pc] >> 8);
            const uint32_t next = uint32_t(pc + 1 + island::inline_cache_units(raw));
            body.push_back({start, next, arg, UINT32_MAX, next, op});
            pc = next;
            if (body.size() > 64u) valid = false;
        }
        if (!valid || body.empty() || body.back().op != RETURN_VALUE) {
            Py_DECREF(cobj);
            Py_DECREF(callee_obj);
            continue;
        }
        for (const auto& b : body) {
            const bool allowed
                = b.op == RESUME || b.op == NOP || b.op == LOAD_FAST || b.op == LOAD_FAST_CHECK
                  || b.op == LOAD_FAST_BORROW || b.op == LOAD_CONST || b.op == LOAD_SMALL_INT
                  || b.op == BINARY_OP || b.op == UNARY_NEGATIVE || b.op == UNARY_INVERT
                  || b.op == UNARY_NOT || b.op == TO_BOOL || b.op == COMPARE_OP
                  || b.op == BUILD_TUPLE || b.op == RETURN_VALUE;
            if (!allowed || (is_ld_fast(b.op) && b.arg >= argc)) valid = false;
        }
        size_t tuple_k = 0;
        if (body.size() >= 2u && body[body.size() - 2u].op == BUILD_TUPLE) {
            tuple_k = body[body.size() - 2u].arg;
            if (tuple_k < 2u || tuple_k > 4u || i + 1u >= code.size()
                || code[i + 1u].op != UNPACK_SEQUENCE || code[i + 1u].arg != tuple_k)
                valid = false;
        }
        if (!valid) {
            Py_DECREF(cobj);
            Py_DECREF(callee_obj);
            continue;
        }
        std::vector<Decoded> replacement;
        for (const auto& b : body) {
            if (b.op == RESUME || b.op == NOP || b.op == RETURN_VALUE) continue;
            if (b.op == BUILD_TUPLE) continue;
            if (is_ld_fast(b.op))
                replacement.push_back(code[callee_pos + 1u + b.arg]);
            else
                replacement.push_back(b);
        }
        if (tuple_k) {
            for (size_t n = 2; n <= tuple_k; ++n)
                for (size_t j = n; j-- > 1;) replacement.push_back({0, 0, 2, UINT32_MAX, 0, SWAP});
        }
        const size_t erase_end = tuple_k ? i + 2u : i + 1u;
        code.erase(code.begin() + ptrdiff_t(callee_pos), code.begin() + ptrdiff_t(erase_end));
        code.insert(code.begin() + ptrdiff_t(callee_pos), replacement.begin(), replacement.end());
        changed = true;
        i       = callee_pos + replacement.size();
        Py_DECREF(cobj);
        Py_DECREF(callee_obj);
    }
    if (!changed) return false;
    stria::flat_map<uint32_t, uint32_t> pc_map;
    uint32_t                            new_pc = 0;
    for (auto& ins : code) {
        if (ins.origin != UINT32_MAX) pc_map.insert_or_assign(ins.origin, new_pc);
        ins.pc   = new_pc;
        ins.next = new_pc + 1u + island::inline_cache_units(ins.op);
        new_pc   = ins.next;
    }
    for (auto& ins : code) {
        if (ins.origin == UINT32_MAX) continue;
        if (ins.op == JUMP_FORWARD || is_cjump(ins.op) || ins.op == FOR_ITER || is_bjump(ins.op)) {
            const uint32_t old_next = ins.source_next;
            const uint32_t target   = is_bjump(ins.op) ? old_next - ins.arg : old_next + ins.arg;
            const auto     it       = pc_map.find(target);
            if (it == pc_map.end()) return false;
            ins.arg = is_bjump(ins.op) ? ins.next - it->second : it->second - ins.next;
        }
    }
    return true;
}

bool bin_kind_for(uint32_t arg, B& k) noexcept {
    using enum B;
    constexpr B kinds[]
        = {add, bit_and, add, shl, add, mul, add, bit_or, add, shr, sub, div_ieee, bit_xor};
    const auto op = arg % 13u;
    if (arg >= 26 || op == 2 || op == 4 || op == 6 || op == 8) return false;
    k = kinds[op];
    return true;
}

bool rewrite_range_loops(
    PyFunctionObject*      fn,
    PyCodeObject*          co,
    uint32_t               clen,
    std::vector<Decoded>&  code,
    std::vector<uint32_t>& backs
) noexcept {
    bool      watched   = false;
    PyObject* range_obj = Py_NewRef(reinterpret_cast<PyObject*>(&PyRange_Type));
    for (size_t i = 3; i + 1 < code.size(); ++i) {
        const uint32_t na = code[i - 2].arg;
        if (code[i].op != FOR_ITER || code[i - 1].op != GET_ITER || code[i - 2].op != CALL
            || (na != 1 && na != 2))
            continue;
        const bool   pk  = na == 2 && is_ld_fast2(code[i - 3].op);
        const size_t pfx = pk ? 4 : size_t(na + 3);
        if (i < pfx || code[i - pfx].op != LOAD_GLOBAL) continue;
        const uint32_t nidx = code[i - pfx].arg >> 1;
        if (nidx >= uint32_t(PyTuple_GET_SIZE(co->co_names))) continue;
        PyObject* key = PyTuple_GET_ITEM(co->co_names, nidx);
        if (!fn->func_builtins || !PyDict_CheckExact(fn->func_builtins)) continue;
        PyObject*  bound       = nullptr;
        const int  found       = PyDict_GetItemRef(fn->func_builtins, key, &bound);
        const bool exact_range = found == 1 && bound == range_obj;
        Py_XDECREF(bound);
        if (!exact_range) continue;
        bool ok = pk;
        for (uint32_t j = 0; !pk && j < na; ++j) {
            const uint8_t aop = code[i - pfx + 1 + j].op;
            ok                = (j == 0 ? true : ok) && (aop == LOAD_SMALL_INT || is_ld_fast(aop));
        }
        if (!ok || !fn->func_globals || !PyDict_CheckExact(fn->func_globals) || !fn->func_builtins
            || !PyDict_CheckExact(fn->func_builtins))
            continue;
        // Subscribe before either binding read, including on free-threaded CPython.
        auto* meta = lookup_fn_meta(fn);
        if (meta && !subscribe_dict_watch(fn->func_globals, meta, key)) continue;
        if (meta && !subscribe_dict_watch(fn->func_builtins, meta, key)) continue;
        PyObject *gv = nullptr, *bv = nullptr;
        if (PyDict_GetItemRef(fn->func_globals, key, &gv) != 0) {
            Py_XDECREF(gv);
            PyErr_Clear();
            continue;
        }
        const int  brc = PyDict_GetItemRef(fn->func_builtins, key, &bv);
        const bool bok = brc == 1 && bv == reinterpret_cast<PyObject*>(&PyRange_Type);
        Py_XDECREF(bv);
        PyErr_Clear();
        if (!bok) continue;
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
    Py_DECREF(range_obj);
    return watched;
}

struct Lifter {
    PyFunctionObject*            fn = nullptr;
    PyCodeObject*                co = nullptr;
    substrate::compile_arena&    arena;
    prim::prim_graph&            resume_g;
    prim::slot_ssa_builder&      ssa;
    const std::vector<int32_t>&  pc_to_bb;
    const std::vector<int32_t>&  dense_bb;
    const std::vector<uint32_t>& range_backs;
    PyObject*&                   pinned_const;
    uint16_t                     nlocals = 0, range_cp = UINT16_MAX;
    uint32_t                     bb32 = 0;
    bool                         emit = false, term = false;

    prim::graph_builder& gb() noexcept { return ssa.emit(); }
    uint32_t bb_at(uint32_t pc) const noexcept { return uint32_t(dense_bb[size_t(pc_to_bb[pc])]); }
    bool     push(BlockState& st, AnyVal v, R r) {
        if (emit && unsigned(r) < 128) ssa.push_eval(bb32, v);
        st.stack.push_back(r);
        return true;
    }
    StackVal pop(BlockState& st) {
        const auto r = st.stack.back();
        st.stack.pop_back();
        return {emit && unsigned(r) < 128 ? ssa.pop_eval(bb32, r) : AnyVal{}, r};
    }
    AnyVal rd_loc(const BlockState& st, uint32_t sl) {
        return emit && unsigned(st.locals[sl]) < 128 ?
                   ssa.read_local(bb32, uint16_t(sl), st.locals[sl]) :
                   AnyVal{};
    }
    bool wr_loc(BlockState& st, uint32_t sl, StackVal v) {
        st.locals[sl] = v.rep;
        if (emit && unsigned(v.rep) < 128) ssa.write_local(bb32, uint16_t(sl), v.v);
        return true;
    }
    bool push_loc(BlockState& st, uint32_t sl) {
        return sl < nlocals && st.locals[sl] != R::void_ && push(st, rd_loc(st, sl), st.locals[sl]);
    }

    StackVal promote(StackVal v, R dst) {
        if (v.rep == dst) return v;
        if (emit) {
            prim::prim_node nd{uint8_t(prim::prim_op::cast), dst, 0, 0, 0, 0, 0, 0};
            nd.subop = uint8_t(
                dst == R::f64 ? prim::cast_kind::int_to_float_ieee : prim::cast_kind::widen_exact
            );
            nd.policy = uint8_t(v.rep);
            nd.lhs    = v.v.id;
            v.v.id    = resume_g.emit_inst(bb32, nd, gb().loc());
        }
        v.rep = dst;
        return v;
    }

    bool classify_watched_val(BlockState& st, PyObject* value) {
        const auto& intr = stdlib_intrinsics();
        unsigned    tag  = 0;
        if (value == reinterpret_cast<PyObject*>(&PyFloat_Type))
            tag = 1;
        else if (value == reinterpret_cast<PyObject*>(&PyLong_Type))
            tag = 2;
        else if (is_stdlib_math(value, intr)) {
            if (pinned_const && pinned_const != value) return false;
            if (!pinned_const) pinned_const = Py_NewRef(value);
            tag = 31;
        } else if (value && Py_IS_TYPE(value, &PyCFunction_Type)) {
            PyObject* self = PyCFunction_GET_SELF(value);
            for (unsigned i = 1; i < 12u; ++i)
                if (PyCFunction_GET_FUNCTION(value) == intr.functions[i]
                    && reinterpret_cast<PyCFunctionObject*>(value)->m_ml == intr.method_defs[i]
                    && intr.method_defs[i] != nullptr
                    && PyCFunction_GET_FLAGS(value) == (i == 6 || i >= 10 ? METH_FASTCALL : METH_O)
                    && is_stdlib_math(self, intr))
                    tag = i + 3u;
            if (PyCFunction_GET_FUNCTION(value) == intr.builtin_abs
                && reinterpret_cast<PyCFunctionObject*>(value)->m_ml == intr.builtin_abs_ml
                && intr.builtin_abs_ml != nullptr && self && PyModule_CheckExact(self)
                && PyModule_GetDef(self) == intr.builtins_def
                && PyCFunction_GET_FLAGS(value) == METH_O)
                tag = 3u;
        }
        return tag != 0u && push(st, {}, R(128u + tag));
    }

    bool watched_load(BlockState& st, PyObject* dict, PyObject* key) {
        if (!dict || !PyDict_CheckExact(dict)) return false;
        auto* meta = lookup_fn_meta(fn);
        if (meta && !subscribe_dict_watch(dict, meta, key)) return false;
        PyObject* value = nullptr;
        if (PyDict_GetItemRef(dict, key, &value) < 0) return false;
        const bool ok = classify_watched_val(st, value);
        Py_XDECREF(value);
        return ok;
    }

    bool numeric_call(const Decoded& ins, BlockState& st) {
        const auto count = ins.arg;
        if (count == 0 || count > 2 || st.stack.size() < count + 1) return false;
        size_t callee = st.stack.size() - count - 1;
        if (unsigned(st.stack[callee]) == 160) {
            if (callee == 0) return false;
            --callee;
        }
        const auto cr = unsigned(st.stack[callee]);
        if (cr < 129 || cr > 142) return false;
        const unsigned tag = cr - 128;
        if (tag < 1 || tag > 14 || count != (tag >= 13 ? 2u : 1u)) return false;
        StackVal args[2]{};
        for (size_t i = count; i-- > 0;) args[i] = pop(st);
        if (!st.stack.empty() && unsigned(st.stack.back()) == 160) (void)pop(st);
        (void)pop(st);
        if (!st.stack.empty() && unsigned(st.stack.back()) == 160) (void)pop(st);
        for (unsigned i = 0; i < count; ++i)
            if (args[i].rep != R::i64 && args[i].rep != R::f64 && args[i].rep != R::bool_)
                return false;
        if (tag == 1) {
            auto v = promote(args[0], R::f64);
            return push(st, v.v, v.rep);
        }
        if (tag == 2) {
            if (args[0].rep == R::f64) return false;
            auto v = promote(args[0], R::i64);
            return push(st, v.v, v.rep);
        }
        // Integer abs and float-to-int need checked scalar operations.
        if (tag == 11 || tag == 12) return false;
        if (tag == 3 && args[0].rep != R::f64) {
            auto   x = promote(args[0], R::i64);
            AnyVal v{};
            if (emit) {
                uint16_t cp = 0;
                if (!alloc_cp(st, ins.pc * 2u, {&x, 1}, cp)) return false;
                v = gb().unary<int64_t>(prim::unary_kind::abs, {x.v.id}, P::deopt_on_ovf, cp);
            }
            return push(st, v, R::i64);
        }
        for (unsigned i = 0; i < count; ++i) args[i] = promote(args[i], R::f64);
        AnyVal result{};
        if (emit) {
            uint16_t cp = 0;
            if (!alloc_cp(st, ins.pc * 2u, {args, count}, cp)) return false;

            const prim::val<double> x{args[0].v.id};
            const auto              zero = gb().constant<double>(0.0);
            if (tag == 4 || tag == 9)
                gb().guard_pred(
                    gb().compare<double>(
                        tag == 4 ? prim::cmp_pred::ge : prim::cmp_pred::gt, x, zero
                    ),
                    cp
                );
            if (tag >= 5 && tag <= 7)
                gb().guard_pred(
                    gb().compare<double>(
                        prim::cmp_pred::ne,
                        gb().call_libm1(std::fabs, x),
                        gb().constant<double>(INFINITY)
                    ),
                    cp
                );
            double (*unary[])(double)
                = {std::fabs,
                   std::sqrt,
                   std::sin,
                   std::cos,
                   std::tan,
                   std::exp,
                   std::log,
                   std::fabs,
                   std::floor,
                   std::ceil};
            result = tag >= 13 ?
                         AnyVal{gb().call_libm2(
                                        tag == 13 ?
                                            &prim::cpython_hypot :
                                            static_cast<double (*)(double, double)>(std::copysign),
                                        x,
                                        {args[1].v.id}
                         )
                                    .id} :
                         AnyVal{gb().call_libm1(unary[tag - 3], x).id};
            // Let CPython reproduce domain and overflow errors for non-finite results.
            if (tag == 8) {
                const auto finite = gb().call_libm1(std::fabs, {result.id});
                gb().guard_pred(
                    gb().compare<double>(
                        prim::cmp_pred::lt, finite, gb().constant<double>(INFINITY)
                    ),
                    cp
                );
            }
        }
        return push(st, result, R::f64);
    }

    bool load_const(uint32_t idx, StackVal& out) {
        if (idx >= uint32_t(PyTuple_GET_SIZE(co->co_consts))) return false;
        PyObject*  c = PyTuple_GET_ITEM(co->co_consts, idx);
        const auto r = PyBool_Check(c)       ? R::bool_ :
                       PyLong_CheckExact(c)  ? R::i64 :
                       PyFloat_CheckExact(c) ? R::f64 :
                                               R::void_;
        if (r == R::void_) return false;
        out = {{}, r};
        if (!emit) return true;
        if (r == R::i64) {
            int             ovf = 0;
            const long long iv  = PyLong_AsLongLongAndOverflow(c, &ovf);
            if (ovf || PyErr_Occurred()) {
                PyErr_Clear();
                return false;
            }
            out = {gb().constant<int64_t>(int64_t(iv)), r};
        } else if (r == R::f64) {
            out = {gb().constant<double>(PyFloat_AS_DOUBLE(c)), r};
        } else {
            out = {gb().constant<bool>(c == Py_True), r};
        }
        return true;
    }

    bool add_cp(BlockState& st, uint32_t off, uint16_t cp_id, std::span<const StackVal> extra) {
        substrate::arena_vec<prim::slot_binding> binds(arena);
        for (uint16_t sl = 0; sl < nlocals; ++sl)
            if (st.locals[sl] != R::void_
                && !binds.push_back({rd_loc(st, sl).id, sl, st.locals[sl]}))
                return false;
        std::vector<StackVal> live(st.stack.size());
        for (size_t i = live.size(); i-- > 0;) live[i] = pop(st);
        for (const auto& it : live) push(st, it.v, it.rep);
        uint32_t tmp  = nlocals;
        auto     btmp = [&](const StackVal& it) {
            if (unsigned(it.rep) >= 128) return true;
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
        out = range_backs.empty() ? uint16_t(resume_g.cutpoints.size()) : range_cp;
        if (!range_backs.empty()) return true;
        return add_cp(st, off, out, extra);
    }

    /// One transfer function validates scalar opcodes and emits their common PrimIR form.
    bool scalar(const Decoded& ins, BlockState& st) {
        using enum prim::prim_op;
        using enum R;
        using enum prim::cmp_pred;
        struct Rule {
            uint8_t       op;
            prim::prim_op prim;
            uint8_t       sub;
            uint8_t       count;
        };
        constexpr Rule rules[]
            = {{UNARY_NEGATIVE, unary, uint8_t(prim::unary_kind::neg), 1},
               {UNARY_INVERT, unary, uint8_t(prim::unary_kind::bit_not), 1},
               {UNARY_NOT, compare, uint8_t(prim::cmp_pred::eq), 1},
               {TO_BOOL, compare, uint8_t(prim::cmp_pred::ne), 1},
               {COMPARE_OP, compare, 0, 2},
               {BINARY_OP, binary, 0, 2}};
        const auto* rule = std::find_if(std::begin(rules), std::end(rules), [&](const Rule& r) {
            return r.op == ins.op;
        });
        if (rule == std::end(rules) || st.stack.size() < rule->count) return false;
        StackVal rhs = rule->count == 2 ? pop(st) : StackVal{};
        StackVal lhs = pop(st);
        auto     r   = lhs.rep;
        if (r != i64 && r != f64 && r != bool_) return false;
        if (rule->count == 2) {
            if (rhs.rep != i64 && rhs.rep != f64 && rhs.rep != bool_) return false;
            // Mixed float comparisons need Python's exact integer comparison semantics.
            if (ins.op == COMPARE_OP && (r == f64) != (rhs.rep == f64)) return false;
            const bool int_true_div
                = ins.op == BINARY_OP && ins.arg % 13 == 11 && r != f64 && rhs.rep != f64;
            r = r == f64 || rhs.rep == f64 || int_true_div ? f64 : i64;
            if (ins.op == BINARY_OP && lhs.rep == bool_ && rhs.rep == bool_
                && (ins.arg % 13 == 1 || ins.arg % 13 == 7 || ins.arg % 13 == 12))
                r = bool_;
            if (int_true_div && emit && (lhs.rep == i64 || rhs.rep == i64)) {
                uint16_t       cp   = 0;
                const StackVal iv[] = {lhs, rhs};
                if (!alloc_cp(st, ins.pc * 2u, iv, cp)) return false;
                const auto lo = gb().constant<int64_t>(-(int64_t{1} << 53));
                const auto hi = gb().constant<int64_t>(int64_t{1} << 53);
                for (const StackVal& op : iv) {
                    if (op.rep != i64) continue;
                    gb().guard_pred(gb().compare<int64_t>(ge, {op.v.id}, lo), cp);
                    gb().guard_pred(gb().compare<int64_t>(le, {op.v.id}, hi), cp);
                }
            }
            lhs = promote(lhs, r);
            rhs = promote(rhs, r);
        } else if (r == bool_ && ins.op != UNARY_NOT && ins.op != TO_BOOL) {
            lhs = promote(lhs, i64);
            r   = i64;
        }
        prim::prim_node nd{uint8_t(rule->prim), r, rule->sub, 0, 0, 0, lhs.v.id, rhs.v.id};
        bool            trap = ins.op == UNARY_NEGATIVE && r == i64;
        if (ins.op == BINARY_OP) {
            B          k{};
            const auto a  = ins.arg;
            const bool dm = a == 2 || a == 15 || a == 6 || a == 19;
            if (!dm && !bin_kind_for(a, k)) return false;
            const bool bits = !dm && k >= B::bit_and;
            if ((r == f64 && bits) || (r == i64 && !dm && k == B::div_ieee)) return false;
            nd.op    = uint8_t(dm ? divmod_floor : binary);
            nd.subop = dm ? uint8_t((a % 13) == 2 ? 0 : 1) : uint8_t(k);
            trap     = dm || (r == f64 && k == B::div_ieee) || (r == i64 && (!bits || k >= B::shl));
            nd.policy = uint8_t(dm || r == f64 ? P::deopt_on_zero_or_neg : P::deopt_on_ovf);
        } else if (ins.op == COMPARE_OP) {
            constexpr prim::cmp_pred preds[] = {lt, le, eq, ne, gt, ge};
            if ((ins.arg >> 5) >= std::size(preds)) return false;
            nd.subop = uint8_t(preds[ins.arg >> 5]);

        } else if (
            (ins.op == UNARY_NOT && r != bool_) || (ins.op == UNARY_INVERT && r != i64)
            || (ins.op == UNARY_NEGATIVE && r == bool_)
        ) {
            return false;
        }
        nd.rep = rule->prim == compare ? bool_ : r;
        AnyVal v{};
        if (emit) {
            if (rule->prim == compare) {
                nd.policy = uint8_t(r);
                if (rule->count == 1) {
                    const AnyVal z = prim::visit_scalar_rep(r, [&](auto t) -> AnyVal {
                        return gb().constant<typename decltype(t)::type>(0);
                    });
                    nd.rhs         = z.id;
                }
            } else if (trap) {
                const StackVal ops[] = {lhs, rhs};
                if (!alloc_cp(st, ins.pc * 2u, {ops, rule->count}, nd.aux_id)) return false;
                if (ins.op == UNARY_NEGATIVE) nd.policy = uint8_t(P::deopt_on_ovf);
            } else {
                nd.policy = uint8_t(P::wrap);
            }
            v.id = resume_g.emit_inst(bb32, nd, gb().loc());
        }
        return push(st, v, nd.rep);
    }

    bool step(const Decoded& ins, BlockState& st) {
        const uint32_t a = ins.arg, off = ins.pc * 2u;
        if (emit) {
            const int32_t ln = PyCode_Addr2Line(co, int(off));
            ssa.set_loc(off, ln);
            gb().set_loc(off, ln);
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
        case LOAD_SMALL_INT: {
            const AnyVal v = emit ? AnyVal{gb().constant<int64_t>(int64_t(a)).id} : AnyVal{};
            return push(st, v, R::i64);
        }
        case LOAD_GLOBAL: {
            const auto idx = a >> 1;
            if (idx >= uint32_t(PyTuple_GET_SIZE(co->co_names))) return false;
            PyObject* key = PyTuple_GET_ITEM(co->co_names, idx);
            if (!PyDict_CheckExact(fn->func_globals) || !PyDict_CheckExact(fn->func_builtins))
                return false;
            auto* meta = lookup_fn_meta(fn);
            if (meta
                && (!subscribe_dict_watch(fn->func_globals, meta, key)
                    || !subscribe_dict_watch(fn->func_builtins, meta, key)))
                return false;
            PyObject* value = nullptr;
            int       found = PyDict_GetItemRef(fn->func_globals, key, &value);
            if (found == 0) found = PyDict_GetItemRef(fn->func_builtins, key, &value);
            if (found <= 0) {
                Py_XDECREF(value);
                return false;
            }
            const bool ok = (!(a & 1u) || push(st, {}, R(160))) && classify_watched_val(st, value);
            Py_DECREF(value);
            return ok && !((a & 1u) && unsigned(st.stack.back()) == 159u);
        }
        case LOAD_ATTR: {
            if ((a & 1u) || st.stack.empty() || unsigned(st.stack.back()) != 159u || !pinned_const
                || !PyModule_CheckExact(pinned_const))
                return false;
            (void)pop(st);
            const auto idx = a >> 1;
            if (idx >= uint32_t(PyTuple_GET_SIZE(co->co_names))) return false;
            if (emit) {
                uint16_t cp = 0;
                if (!alloc_cp(st, off, {}, cp)) return false;
                const auto mod_ref = gb().constant<prim::obj_ref>(
                    prim::obj_ref{reinterpret_cast<uint64_t>(pinned_const)},
                    prim::borrow_kind::pinned_const
                );
                const auto tp = gb().load_field<int64_t>(mod_ref, 0u);
                gb().guard_pred(
                    gb().compare<int64_t>(
                        prim::cmp_pred::eq,
                        tp,
                        gb().constant<int64_t>(reinterpret_cast<int64_t>(&PyModule_Type))
                    ),
                    cp
                );
            }
            return watched_load(
                st, PyModule_GetDict(pinned_const), PyTuple_GET_ITEM(co->co_names, idx)
            );
        }
        case PUSH_NULL: return push(st, {}, R(160));
        case CALL: return numeric_call(ins, st);
        case LOAD_COMMON_CONSTANT: {
            if (a != 9u && a != 10u && a != 11u) return false;
            if (a == 11u)
                return push(st, emit ? AnyVal{gb().constant<int64_t>(-1).id} : AnyVal{}, R::i64);
            return push(st, emit ? AnyVal{gb().constant<bool>(a == 9u).id} : AnyVal{}, R::bool_);
        }
        case LOAD_CONST: {
            StackVal sv{};
            return load_const(a, sv) && push(st, sv.v, sv.rep);
        }
        case STORE_FAST: return a < nlocals && !st.stack.empty() && wr_loc(st, a, pop(st));
        case STORE_FAST_STORE_FAST: {
            const uint32_t x = (a >> 4) & 15u, y = a & 15u;
            if (x >= nlocals || y >= nlocals || st.stack.size() < 2u) return false;
            const auto vy = pop(st), vx = pop(st);
            return wr_loc(st, x, vx) && wr_loc(st, y, vy);
        }
        case STORE_FAST_LOAD_FAST: {
            const uint32_t s = (a >> 4) & 15u, l = a & 15u;
            if (s >= nlocals || st.stack.empty()) return false;
            return wr_loc(st, s, pop(st)) && push_loc(st, l);
        }
        case POP_TOP:
        case POP_ITER: {
            const size_t n = ins.op == POP_TOP ? 1 : 2;
            if (st.stack.size() < n) return false;
            for (size_t i = 0; i < n; ++i) (void)pop(st);
            return true;
        }
        case COPY:
        case SWAP: {
            if (a == 0u || a > st.stack.size() || (ins.op == SWAP && a < 2u)) return false;
            std::vector<StackVal> sv(a);
            for (uint32_t i = 0; i < a; ++i) sv[i] = pop(st);
            if (ins.op == SWAP) std::swap(sv.front(), sv.back());
            for (auto it = sv.rbegin(); it != sv.rend(); ++it) push(st, it->v, it->rep);
            if (ins.op == COPY) push(st, sv.back().v, sv.back().rep);
            return true;
        }
        case OP_RANGE_CALL: {
            if ((a != 1u && a != 2u) || st.stack.size() < a) return false;
            const auto   stop  = pop(st);
            const AnyVal z     = emit ? AnyVal{gb().constant<int64_t>(0).id} : AnyVal{};
            const auto   start = a == 2u ? pop(st) : StackVal{z, R::i64};
            if (start.rep != R::i64 || stop.rep != R::i64) return false;
            return push(st, start.v, R::i64) && push(st, stop.v, R::i64);
        }
        case OP_RANGE_FOR_ITER: {
            const size_t n = st.stack.size();
            if (n < 2u || st.stack[n - 1] != R::i64 || st.stack[n - 2] != R::i64) return false;
            if (emit) {
                const auto stop = pop(st), cur = pop(st);
                const auto c = gb().compare<int64_t>(prim::cmp_pred::lt, {cur.v.id}, {stop.v.id});
                push(st, cur.v, R::i64);
                push(st, stop.v, R::i64);
                ssa.emit_branch(c, bb_at(ins.next), bb_at(ins.next + a));
                term = true;
            }
            return true;
        }
        case OP_RANGE_STORE:
        case OP_RANGE_STORE_LOAD: {
            const uint32_t s = ins.op == OP_RANGE_STORE ? a : ((a >> 4) & 15u), l = a & 15u;
            const size_t   n = st.stack.size();
            if (s >= nlocals || n < 2u || st.stack[n - 1] != R::i64 || st.stack[n - 2] != R::i64)
                return false;
            const auto stop = pop(st), ind = pop(st);
            push(st, ind.v, R::i64);
            push(st, stop.v, R::i64);
            wr_loc(st, s, ind);
            return ins.op != OP_RANGE_STORE_LOAD || push_loc(st, l);
        }
        case UNARY_NEGATIVE:
        case UNARY_INVERT:
        case UNARY_NOT:
        case TO_BOOL:
        case COMPARE_OP:
        case BINARY_OP: return scalar(ins, st);
        case RETURN_VALUE:
        case OP_TUPLE_RETURN: {
            const size_t count = ins.op == RETURN_VALUE ? 1u : a;
            if (count < 1u || count > 4u || st.stack.size() != count) return false;
            AnyVal vals[4]{};
            for (size_t i = count; i-- > 0;) {
                auto v = pop(st);
                if (unsigned(v.rep) >= 128) return false;
                if (emit && v.rep == R::obj_ref) v.v = gb().retain_ref({v.v.id});
                vals[i] = v.v;
            }
            if (emit) {
                ssa.emit_return({vals, count});
                term = true;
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
                const auto nxt
                    = gb().binary<int64_t>(B::add, {ind.v.id}, gb().constant<int64_t>(1));
                push(st, nxt, R::i64);
                push(st, stop.v, R::i64);
            } else if (ins.op == JUMP_BACKWARD) {
                const auto cp = uint16_t(resume_g.cutpoints.size());
                if (!add_cp(st, off, cp, {})) return false;
                gb().safepoint_poll(cp);
            }
            ssa.emit_jump(bb_at(tgt));
            term = true;
            return true;
        }
        case POP_JUMP_IF_FALSE:
        case POP_JUMP_IF_TRUE: {
            if (st.stack.empty()) return false;
            const auto cond = pop(st);
            if (cond.rep != R::bool_) return false;
            if (emit) {
                const uint32_t t = bb_at(ins.next + a), f = bb_at(ins.next);
                const bool     jf = ins.op == POP_JUMP_IF_FALSE;
                ssa.emit_branch({cond.v.id}, jf ? f : t, jf ? t : f);
                term = true;
            }
            return true;
        }
        default: return false;
        }
    }
};

}   // namespace

void init_stdlib_intrinsics() noexcept { (void)stdlib_intrinsics(); }

LiftOutput lift_py315_to_prim(
    PyFunctionObject* fn, RepSpan param_reps, bool is_free_threaded, substrate::compile_arena& arena
) noexcept {
    LiftOutput out{};
    auto       fail = [&](LiftStatus s) noexcept {
        Py_CLEAR(out.pinned_const);
        out.status = s;
        return out;
    };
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
        if (r != R::i64 && r != R::f64 && r != R::bool_ && r != R::obj_ref)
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
        code.push_back({cur, next, arg, cur, next, op});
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

    for (size_t i = 0; i + 1 < code.size(); ++i)
        if (code[i].op == BUILD_TUPLE && code[i].arg >= 2u && code[i].arg <= 4u
            && code[i + 1].op == RETURN_VALUE) {
            code[i + 1].op  = OP_TUPLE_RETURN;
            code[i + 1].arg = code[i].arg;
            code[i].op      = NOP;
        }

    const bool inlined = inline_pure_global_calls(fn, co, code);
    if (inlined) {
        clen = Py_ssize_t(code.empty() ? 0u : code.back().next);
        if (clen <= 0) return fail(LiftStatus::UnsupportedOpcode);
        starts.assign(size_t(clen), 0);
        for (const auto& ins : code) starts[ins.pc] = 1;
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
    for (const auto& ins : code) {
        const auto bi = size_t(
            std::upper_bound(leaders.begin(), leaders.end(), ins.pc) - leaders.begin() - 1
        );
        blocks[bi].push_back(&ins);
    }

    const auto              nlocals = uint16_t(co->co_nlocals);
    std::vector<BlockState> states(bcount);
    for (auto& s : states) s.locals.assign(nlocals, R::void_);
    states[0].seeded = true;
    for (Py_ssize_t i = 0; i < co->co_argcount; ++i)
        states[0].locals[size_t(i)] = param_reps[size_t(i)];

    prim::prim_graph       resume_g(arena, nlocals);
    prim::slot_ssa_builder ssa(resume_g, nlocals, uint16_t(co->co_stacksize + 16));
    Lifter                 lf{
        fn, co, arena, resume_g, ssa, pc_to_bb, dense_bb, range_backs, out.pinned_const, nlocals
    };

    auto merge = [&](size_t dst, const BlockState& src) {
        auto& d = states[dst];
        if (!d.seeded) {
            d        = src;
            d.seeded = true;
            return true;
        }
        if (d.stack != src.stack) {
            out.status = LiftStatus::StackMismatch;
            return false;
        }
        bool chg = false;
        for (size_t i = 0; i < nlocals; ++i) {
            if (d.locals[i] == src.locals[i]) continue;
            if (d.locals[i] != R::void_ && src.locals[i] != R::void_) {
                out.status = LiftStatus::UnsupportedOpcode;
                return false;
            }
            chg |= d.locals[i] != R::void_;
            d.locals[i] = R::void_;
        }
        return chg;
    };

    std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> work;
    work.push(0);
    while (!work.empty() && out.status == LiftStatus::Ok) {
        const size_t b = work.top();
        work.pop();
        BlockState cur = states[b];
        for (const Decoded* ins : blocks[b])
            if (!lf.step(*ins, cur)) {
                out.offending_opcode    = ins->op;
                out.offending_bc_offset = ins->pc * 2u;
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
        if (states[b].seeded) {
            dense_bb[b] = int32_t(reach.size());
            reach.push_back(b);
        }

    lf.emit = true;
    for (size_t cb = 0; cb < reach.size(); ++cb) {
        const size_t b = reach[cb];
        lf.bb32        = uint32_t(cb);
        lf.term        = false;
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
