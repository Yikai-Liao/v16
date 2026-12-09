#pragma once

// ============================================================================
// Python 3.15+ Static, PEP 649 Type-Hint & Shape Metadata Analysis
// ============================================================================

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>

#include "py_runtime.hpp"
#include "substrate/compile_arena.hpp"
#include "v16/watcher_graph.hpp"

namespace v16 {

inline ParamHints extract_param_hints(
    PyFunctionObject* fn, PyCodeObject* co, uint64_t trusted_hint_mask) noexcept {
    ParamHints out{};
    if (!fn || !co) return out;
    const int n = std::min<int>(co->co_argcount, int(ParamHints::kMax));
    out.count = size_t(std::max<int>(n, 0));
    if (n <= 0 || trusted_hint_mask == 0ULL) return out;
    PyObject* ann = nullptr;
    bool has_ann_fn = false, non_exact = false;
    Py_BEGIN_CRITICAL_SECTION(fn);
    has_ann_fn = (fn->func_annotate != nullptr);
    if (fn->func_annotations) {
        if (PyDict_CheckExact(fn->func_annotations)) ann = Py_NewRef(fn->func_annotations);
        else non_exact = true;
    }
    Py_END_CRITICAL_SECTION();
    if (!ann || (PyDict_Size(ann) == 0 && has_ann_fn)) {
        Py_XDECREF(ann);
        if ((!has_ann_fn && !non_exact) ||
            !(ann = rt::get_annotations_forwardref(reinterpret_cast<PyObject*>(fn)))) return out;
    }
    if (PyDict_Size(ann) > 0) {
        for (int i = 0; i < n; ++i) {
            if (((trusted_hint_mask >> unsigned(i)) & 1ULL) == 0ULL) continue;
            PyObject* h = nullptr;
            const int rc = PyDict_GetItemRef(ann, PyTuple_GET_ITEM(co->co_localsplusnames, i), &h);
            if (rc > 0 && h) { out[size_t(i)] = rt::classify_hint_obj(h); Py_DECREF(h); }
            else if (rc < 0) PyErr_Clear();
        }
    }
    Py_DECREF(ann);
    return out;
}

namespace detail {

using AttrLayout = rt::PicAttrLayout;

[[nodiscard]] inline bool decode_bc_scalar_const(
    PyCodeObject* co, uint8_t op, int arg, bool as_f64, int64_t& out_i, double& out_f) noexcept {
    if (op == LOAD_SMALL_INT) return (out_i = arg), (out_f = double(arg)), true;
    if (op != LOAD_CONST || arg < 0 || arg >= PyTuple_GET_SIZE(co->co_consts)) return false;
    PyObject* c = PyTuple_GET_ITEM(co->co_consts, arg);
    if (as_f64 && PyFloat_CheckExact(c)) return (out_f = PyFloat_AS_DOUBLE(c)), true;
    if (!PyLong_CheckExact(c) || PyBool_Check(c)) return false;
    int ov = 0;
    if (!as_f64) return (out_i = int64_t(PyLong_AsLongLongAndOverflow(c, &ov))), (ov == 0);
    out_f = PyLong_AsDouble(c);
    return !PyErr_Occurred() || (PyErr_Clear(), false);
}

inline bool watch_dict_expect(PyObject* dict, PyObject* key, PyObject* expected,
                              CompiledPyUnit& unit, bool any_nonnull = false) {
    PyObject* val = nullptr;
    const bool ok = WatcherGraph::instance().watched_dict_lookup(dict, key, val) &&
                    (any_nonnull ? (val != nullptr) : (val == expected));
    PyObject* rec = ok ? val : nullptr;
    Py_XDECREF(val);
    if (ok) unit.watched_dict_keys.push_back({dict, key, rec});
    return ok;
}

inline AttrLayout resolve_attr_offset(PyTypeObject* tp, PyObject* name) noexcept {
    return (tp && (tp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
            !WatcherGraph::instance().watch_before_read_type(tp))
        ? AttrLayout{} : rt::resolve_pic_attr_layout(tp, name);
}

inline PyObject* peek_live_attr_value(PyObject* inst, const AttrLayout& lay) noexcept {
    if (!inst || !lay.found) return nullptr;
    const char* base = reinterpret_cast<const char*>(inst);
    if (!lay.is_slot &&
        !*reinterpret_cast<const uint8_t*>(base + Py_TYPE(inst)->tp_basicsize +
                                           abi::PYDICTV_VALID_OFF)) return nullptr;
    return *reinterpret_cast<PyObject* const*>(base + lay.offset);
}

inline bool check_fixed_slot_class(PyTypeObject* tp, int& out_k) noexcept {
    if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) || (tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) ||
        tp->tp_itemsize != 0 || tp->tp_basicsize < abi::PYOBJECT_SIZE + 8 ||
        tp->tp_basicsize > abi::PYOBJECT_SIZE + 128 ||
        ((tp->tp_basicsize - abi::PYOBJECT_SIZE) % 8 != 0) ||
        !tp->tp_dict || !PyDict_Check(tp->tp_dict) || PyUnstable_Type_AssignVersionTag(tp) == 0)
        return false;
    const int k = int((tp->tp_basicsize - abi::PYOBJECT_SIZE) / 8);
    int cnt = 0; Py_ssize_t pos = 0; PyObject *key = nullptr, *val = nullptr;
    while (PyDict_Next(tp->tp_dict, &pos, &key, &val)) {
        if (Py_TYPE(val) != &PyMemberDescr_Type) continue;
        auto* md = reinterpret_cast<PyMemberDescrObject*>(val);
        int idx = int((md->d_member->offset - abi::PYOBJECT_SIZE) / 8);
        if (md->d_member->type != Py_T_OBJECT_EX || idx < 0 || idx >= k) return false;
        ++cnt;
    }
    return cnt == k && ((out_k = k), true);
}

struct AttrHint {
    ValType vt = ValType::PyObj; PyTypeObject* cls = nullptr; bool nullable = false;
};

inline AttrHint classify_attr_annotation(PyObject* h) noexcept {
    if (!h) return {};
    bool nul = false;
    ParamHint ph = rt::classify_hint_obj(h);
    if (ph.kind == HintKind::None) {
        if (PyObject* ua = PyObject_GetAttrString(h, "__args__")) {
            if (PyTuple_Check(ua) && PyTuple_GET_SIZE(ua) == 2) {
                PyObject *a0 = PyTuple_GET_ITEM(ua, 0), *a1 = PyTuple_GET_ITEM(ua, 1);
                auto* ntp = reinterpret_cast<PyObject*>(Py_TYPE(Py_None));
                if (a0 == ntp || a1 == ntp) {
                    ph = rt::classify_hint_obj(a0 == ntp ? a1 : a0);
                    nul = (ph.kind != HintKind::None);
                }
            }
            Py_DECREF(ua);
        } else PyErr_Clear();
    }
    return (ph.kind == HintKind::Float64)    ? AttrHint{ValType::Float64, nullptr, nul}
         : (ph.kind == HintKind::Int64)      ? AttrHint{ValType::Int64, nullptr, nul}
         : (ph.kind == HintKind::Bool)       ? AttrHint{ValType::Bool, nullptr, nul}
         : (ph.kind == HintKind::ExactClass) ? AttrHint{ValType::PyObj, ph.cls, nul} : AttrHint{};
}

inline AttrHint infer_class_attr_hint(PyTypeObject* tp, PyObject* attr_name) noexcept {
    if (!tp || !tp->tp_dict || !PyDict_Check(tp->tp_dict) ||
        PyUnstable_Type_AssignVersionTag(tp) == 0 ||
        ((tp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
         !WatcherGraph::instance().watch_before_read_type(tp))) {
        return {};
    }
    auto probe_str = [&](const char* k) noexcept -> PyObject* {
        PyObject* v = nullptr;
        if (PyDict_GetItemStringRef(tp->tp_dict, k, &v) < 0) PyErr_Clear();
        return v;
    };
    PyObject* ann = probe_str("__annotations__");
    bool lazy = ann && !PyDict_CheckExact(ann);
    if (ann && (lazy || PyDict_Size(ann) == 0)) { Py_DECREF(ann); ann = nullptr; }
    if (!ann && !lazy) {
        for (const char* k : {"__annotate__", "__annotate_func__"}) {
            if (PyObject* fn = probe_str(k)) { Py_DECREF(fn); lazy = true; break; }
        }
    }
    if (!ann && lazy) ann = rt::get_annotations_forwardref(reinterpret_cast<PyObject*>(tp));
    if (ann) {
        PyObject* h = nullptr;
        if (PyDict_GetItemRef(ann, attr_name, &h) < 0) PyErr_Clear();
        Py_DECREF(ann);
        if (h) {
            const AttrHint ah = classify_attr_annotation(h);
            Py_DECREF(h);
            if (ah.vt != ValType::PyObj || ah.cls != nullptr) return ah;
        }
    }
    PyFunctionObject* methods[64];
    size_t n_methods = 0;
    Py_BEGIN_CRITICAL_SECTION(tp->tp_dict);
    Py_ssize_t pos = 0; PyObject *mk = nullptr, *mv = nullptr;
    while (n_methods < 64 && PyDict_Next(tp->tp_dict, &pos, &mk, &mv))
        if (PyFunction_Check(mv))
            methods[n_methods++] = reinterpret_cast<PyFunctionObject*>(Py_NewRef(mv));
    Py_END_CRITICAL_SECTION();

    constexpr uint8_t kMInt = 1u, kMFlt = 2u, kMBool = 4u, kMNone = 8u, kMCls = 16u, kMOther = 32u;
    constexpr uint32_t kIntBinMask = (1u << 1) | (1u << 2) | (1u << 3) | (1u << 6) |
                                     (1u << 7) | (1u << 9) | (1u << 12) | (1u << 19);
    uint8_t mask = 0u;
    PyTypeObject* saw_cls = nullptr;
    for (size_t mi = 0; mi < n_methods; ++mi) {
        PyFunctionObject* mfn = methods[mi];
        auto* co = reinterpret_cast<PyCodeObject*>(mfn->func_code);
        const ParamHints mhints = extract_param_hints(mfn, co);
        auto note_hint = [&](int slot) noexcept {
            if (slot < 0 || size_t(slot) >= mhints.size()) return;
            const ParamHint& ph = mhints[size_t(slot)];
            if (ph.kind == HintKind::Float64) mask |= kMFlt;
            else if (ph.kind == HintKind::Int64) mask |= kMInt;
            else if (ph.kind == HintKind::Bool) mask |= kMBool;
            else if (ph.kind == HintKind::ExactClass && ph.cls)
                mask |= (saw_cls && saw_cls != ph.cls) ? kMOther : ((saw_cls = ph.cls), kMCls);
        };
        uint8_t p1 = 0, p2 = 0, p3 = 0, r1 = 0, r2 = 0; int a1 = 0, a2 = 0, a3 = 0;
        rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
            const uint8_t b = ins.base_op, rb = ins.raw_op; const int a = ins.arg;
            if (b == STORE_ATTR && a < PyTuple_GET_SIZE(co->co_names) &&
                PyUnicode_Compare(PyTuple_GET_ITEM(co->co_names, a), attr_name) == 0) {
                if (p1 == LOAD_FAST_LOAD_FAST || p1 == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
                    note_hint((a1 >> 4) & 0xF);
                } else {
                    const bool skip = (p1 == LOAD_FAST || p1 == LOAD_FAST_BORROW || p1 == SWAP);
                    uint8_t sop = skip ? p2 : p1, srop = skip ? r2 : r1, pop = skip ? p3 : p2;
                    int sa = skip ? a2 : a1, pa = skip ? a3 : a2;
                    if (sop == LOAD_SMALL_INT) mask |= kMInt;
                    else if (sop == LOAD_FAST || sop == LOAD_FAST_BORROW) note_hint(sa);
                    else if (sop == BINARY_OP) {
                        const bool is_mul = (sa == 5 || sa == 18);
                        if (srop == BINARY_OP_ADD_FLOAT || srop == BINARY_OP_SUBTRACT_FLOAT ||
                            srop == BINARY_OP_MULTIPLY_FLOAT || sa == 11 || sa == 24) mask |= kMFlt;
                        else if (srop == BINARY_OP_ADD_INT || srop == BINARY_OP_SUBTRACT_INT ||
                                 srop == BINARY_OP_MULTIPLY_INT ||
                                 (unsigned(sa) < 32u && ((kIntBinMask >> unsigned(sa)) & 1u)) ||
                                 (pop == LOAD_SMALL_INT && !is_mul)) mask |= kMInt;
                        else if (pop == LOAD_CONST && pa < PyTuple_GET_SIZE(co->co_consts)) {
                            PyObject* pc = PyTuple_GET_ITEM(co->co_consts, pa);
                            if (PyFloat_CheckExact(pc)) mask |= kMFlt;
                            else if (!is_mul && PyLong_CheckExact(pc) && !PyBool_Check(pc))
                                mask |= kMInt;
                        }
                    } else if (sop == LOAD_CONST && sa < PyTuple_GET_SIZE(co->co_consts)) {
                        PyObject* c = PyTuple_GET_ITEM(co->co_consts, sa);
                        mask |= (c == Py_None) ? kMNone : PyBool_Check(c) ? kMBool
                              : PyFloat_CheckExact(c) ? kMFlt : PyLong_CheckExact(c) ? kMInt
                                                                                     : kMOther;
                    }
                }
            }
            p3 = p2; a3 = a2; p2 = p1; r2 = r1; a2 = a1; p1 = b; r1 = rb; a1 = a;
            return true;
        });
        Py_DECREF(mfn);
    }
    const uint8_t core = uint8_t(mask & ~kMNone);
    const bool nul = (mask & kMNone) != 0u;
    return (core == kMFlt) ? AttrHint{ValType::Float64, nullptr, nul}
         : (core == kMBool) ? AttrHint{ValType::Bool, nullptr, nul}
         : (core == kMInt)  ? AttrHint{ValType::Int64, nullptr, nul}
         : (core == kMCls && saw_cls) ? AttrHint{ValType::PyObj, saw_cls, nul} : AttrHint{};
}

enum class LibmId : uint8_t {
    None = 0, Sin, Cos, Sqrt, Exp, Log, Fabs, Tan, Floor, Ceil, Pow, Hypot, Atan2
};
inline LibmId identify_libm(PyObject* obj, int& arity) noexcept {
    if (!PyCFunction_Check(obj)) return LibmId::None;
    auto* cf = reinterpret_cast<PyCFunctionObject*>(obj);
    PyObject* mod = cf->m_module;
    if (!mod || !PyUnicode_Check(mod) || PyUnicode_CompareWithASCIIString(mod, "math") != 0)
        if (!cf->m_self || !PyModule_Check(cf->m_self) ||
            std::strcmp(PyModule_GetName(cf->m_self), "math") != 0)
            return PyErr_Clear(), LibmId::None;
    static constexpr const char* kNames[] = {
        "sin", "cos", "sqrt", "exp", "log", "fabs", "tan", "floor", "ceil", "pow", "hypot", "atan2"
    };
    const char* n = cf->m_ml->ml_name;
    for (int i = 0; i < 12; ++i)
        if (std::strcmp(n, kNames[i]) == 0)
            return (arity = (i >= 9) ? 2 : 1), static_cast<LibmId>(i + 1);
    return LibmId::None;
}

inline void scan_mutations(
    v16::substrate::CompileArena& arena, PyFunctionObject* fn, int depth,
    v16::substrate::ArenaHashSet<std::string_view>& mut_attrs,
    v16::substrate::ArenaVec<uint8_t>& mut_params, bool& has_self_rec,
    PyTypeObject* self_tp = nullptr, bool* out_ext = nullptr) noexcept {
    if (!fn || depth > 3) { if (out_ext) *out_ext = true; return; }
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    uint8_t pb = 0, safe_stk[64]; int pa = 0, sp = 0;
    auto eq_any = [](const char* s, std::initializer_list<const char*> xs) noexcept {
        if (!s) return false;
        for (const char* x : xs) if (std::strcmp(s, x) == 0) return true;
        return false;
    };
    auto scan_callee = [&](PyObject* cand, PyTypeObject* next_tp) noexcept -> bool {
        if (!cand || !PyFunction_Check(cand)) return false;
        auto* cfn = reinterpret_cast<PyFunctionObject*>(cand);
        auto* cco = reinterpret_cast<PyCodeObject*>(cfn->func_code);
        const bool ok_shape = cco && depth + 1 < 4 && cfn->func_globals &&
            PyDict_CheckExact(cfn->func_globals) && cco->co_kwonlyargcount == 0 &&
            cco->co_nfreevars == 0 && cco->co_ncellvars == 0 && Py_SIZE(cco) <= 450 &&
            !(cco->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE |
                               CO_ASYNC_GENERATOR)) &&
            rt::for_each_bytecode(cco, [](const rt::DecodedBc& ins) {
                const uint8_t b = ins.base_op;
                return !(b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT ||
                         b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE ||
                         b == SEND || b == IMPORT_NAME || b == DELETE_SUBSCR || b == DELETE_ATTR ||
                         b == DELETE_FAST || b == LOAD_DEREF || b == STORE_DEREF ||
                         b == DELETE_DEREF);
            });
        if (!ok_shape) return (out_ext ? (*out_ext = true) : false), false;
        scan_mutations(arena, cfn, depth + 1, mut_attrs, mut_params, has_self_rec, next_tp,
                       out_ext);
        return true;
    };
    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op; const int a = ins.arg;
        if (b == STORE_ATTR && a < PyTuple_GET_SIZE(co->co_names)) {
            const std::string_view sv = rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, a));
            const char* p = sv.empty() ? nullptr : ((depth > 0) ? arena.dup_cstr(sv) : sv.data());
            if (p) (void)mut_attrs.insert({p, sv.size()});
        }
        if (depth == 0) {
            if (b == STORE_SUBSCR &&
                (pb == LOAD_FAST_LOAD_FAST || pb == LOAD_FAST_BORROW_LOAD_FAST_BORROW) &&
                ((pa >> 4) & 0xF) < int(mut_params.size()))
                mut_params[size_t((pa >> 4) & 0xF)] = 1;
            if (b == LOAD_ATTR && (pb == LOAD_FAST || pb == LOAD_FAST_BORROW) &&
                pa < int(mut_params.size()) && (a >> 1) < PyTuple_GET_SIZE(co->co_names) &&
                eq_any(PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, a >> 1)),
                       {"sort", "append", "pop", "insert", "extend"}))
                mut_params[size_t(pa)] = 1;
        }
        if (b == LOAD_ATTR && (a & 1) && (a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
            PyObject* mnm = PyTuple_GET_ITEM(co->co_names, a >> 1);
            if (depth == 0 && co->co_name && PyUnicode_Compare(mnm, co->co_name) == 0)
                has_self_rec = true;
            bool safe = false;
            if (self_tp && (pb == LOAD_FAST || pb == LOAD_FAST_BORROW) && pa == 0) {
                PyObject* md = _PyType_Lookup(self_tp, mnm);
                if (md == reinterpret_cast<PyObject*>(fn)) {
                    has_self_rec = true; if (out_ext) *out_ext = true;
                } else safe = scan_callee(md, self_tp);
            } else safe = eq_any(PyUnicode_AsUTF8(mnm),
                                 {"append", "sin", "cos", "sqrt", "exp", "log", "fabs", "pow"});
            if (sp < 64) safe_stk[sp++] = safe ? 1u : 0u;
        } else if (b == LOAD_GLOBAL && (a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
            PyObject* nm = PyTuple_GET_ITEM(co->co_names, a >> 1);
            bool safe = eq_any(PyUnicode_AsUTF8(nm),
                               {"range", "len", "abs", "min", "max", "int", "float", "bool",
                                "ord", "enumerate", "isinstance"});
            PyObject* g = nullptr;
            if (fn->func_globals && PyDict_CheckExact(fn->func_globals)) {
                Py_BEGIN_CRITICAL_SECTION(fn->func_globals);
                if (PyDict_GetItemRef(fn->func_globals, nm, &g) < 0) { PyErr_Clear(); g = nullptr; }
                Py_END_CRITICAL_SECTION();
            }
            int ar = 0;
            if (g && identify_libm(g, ar) != LibmId::None) safe = true;
            if (g == reinterpret_cast<PyObject*>(fn) && depth == 0) has_self_rec = safe = true;
            else if (g != reinterpret_cast<PyObject*>(fn) && scan_callee(g, nullptr)) safe = true;
            Py_XDECREF(g);
            if ((a & 1) && sp < 64) safe_stk[sp++] = safe ? 1u : 0u;
        } else if (b == PUSH_NULL) {
            if (sp < 64) safe_stk[sp++] = 0u;
        } else if ((b == CALL || b == CALL_KW) && !(sp > 0 && safe_stk[--sp] != 0) && out_ext) {
            *out_ext = true;
        }
        pb = b; pa = a; return true;
    });
}

inline std::string fmt_ssa(size_t idx, const FlatSsaInst& s) {
    char buf[128];
    int n = std::snprintf(buf, sizeof(buf), "#%zu [L%u] ", idx, s.py_line);
    if (n < 0) return {};
    size_t pos = std::min<size_t>(size_t(n), sizeof(buf) - 1u);
    auto append = [&](const char* fmt, auto... args) {
        if (pos + 1u >= sizeof(buf)) return;
        int w = std::snprintf(buf + pos, sizeof(buf) - pos, fmt, args...);
        if (w > 0) pos = std::min<size_t>(pos + size_t(w), sizeof(buf) - 1u);
    };
    if (s.dst != 0xFFFF) append("%%%u = ", unsigned(s.dst));
    append("ssa.%d", int(s.op));
    if (s.lhs != 0xFFFF) append(" %%%u", unsigned(s.lhs));
    if (s.rhs != 0xFFFF) append(", %%%u", unsigned(s.rhs));
    return std::string(buf, pos);
}

} // namespace detail
} // namespace v16
