#pragma once

// ============================================================================
// Python 3.15+ Static, PEP 649 Type-Hint & Shape Metadata Analysis
// ============================================================================

#include "py_runtime.hpp"

#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace v16::pyjit {

inline std::vector<ParamHint> extract_param_hints(PyFunctionObject* fn, PyCodeObject* co) noexcept {
    std::vector<ParamHint> out(size_t(co->co_argcount));
    if (!fn || (!fn->func_annotate && (!fn->func_annotations || !PyDict_Check(fn->func_annotations) || PyDict_Size(fn->func_annotations) == 0)))
        return out;
    PyObject* ann = rt::get_annotations_forwardref(reinterpret_cast<PyObject*>(fn));
    if (!ann) return out;
    for (int i = 0; i < co->co_argcount; ++i) {
        PyObject* nm = PyTuple_GET_ITEM(co->co_localsplusnames, i);
        if (PyObject* h = PyDict_GetItemWithError(ann, nm)) out[size_t(i)] = rt::classify_hint_obj(h);
        PyErr_Clear();
    }
    Py_DECREF(ann);
    return out;
}

namespace detail {

struct AttrLayout {
    bool found = false;
    bool is_slot = false;
    bool can_store = false;
    uint16_t slot_idx = 0;
    int32_t offset = 0;
};

inline AttrLayout resolve_attr_offset(PyTypeObject* tp, PyObject* name) noexcept {
    const auto p = rt::resolve_pic_attr_layout(tp, name);
    return {p.found, p.is_slot, p.can_store, p.slot_idx, p.offset};
}

inline PyObject* peek_live_attr_value(PyObject* inst, const AttrLayout& lay) noexcept {
    if (!inst || !lay.found) return nullptr;
    const char* base = reinterpret_cast<const char*>(inst);
    if (!lay.is_slot) {
        const uint8_t valid = *reinterpret_cast<const uint8_t*>(base + Py_TYPE(inst)->tp_basicsize + offsetof(PyDictValues, valid));
        if (!valid) return nullptr;
    }
    return *reinterpret_cast<PyObject* const*>(base + lay.offset);
}

inline bool check_fixed_slot_class(PyTypeObject* tp, int& out_k) noexcept {
    if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) || (tp->tp_flags & Py_TPFLAGS_INLINE_VALUES)) return false;
    if (tp->tp_itemsize != 0 || tp->tp_basicsize < 24 || tp->tp_basicsize > 144 || ((tp->tp_basicsize - 16) % 8 != 0)) return false;
    const int k = int((tp->tp_basicsize - 16) / 8);
    if (!tp->tp_dict || !PyDict_Check(tp->tp_dict)) return false;
    int cnt = 0; Py_ssize_t pos = 0; PyObject *key = nullptr, *val = nullptr;
    while (PyDict_Next(tp->tp_dict, &pos, &key, &val)) {
        if (Py_TYPE(val) == &PyMemberDescr_Type) {
            auto* md = reinterpret_cast<PyMemberDescrObject*>(val);
            int idx = int((md->d_member->offset - 16) / 8);
            if (md->d_member->type != Py_T_OBJECT_EX || idx < 0 || idx >= k) return false;
            ++cnt;
        }
    }
    if (cnt != k) return false;
    out_k = k; return true;
}

struct AttrHint { ValType vt = ValType::PyObj; PyTypeObject* cls = nullptr; };

inline AttrHint infer_class_attr_hint(PyTypeObject* tp, PyObject* attr_name) noexcept {
    if (!tp) return {};
    // 1. Check PEP 649 class annotations (e.g. `@dataclass` or typed class fields)
    // Only invoke `get_annotations_forwardref` if the type's dict actually declares annotations;
    // calling `annotationlib.get_annotations(tp)` unconditionally mutates `tp_version_tag`!
    bool has_ann = false;
    if (tp->tp_dict && PyDict_Check(tp->tp_dict)) {
        has_ann = PyDict_GetItemString(tp->tp_dict, "__annotations__") != nullptr ||
                  PyDict_GetItemString(tp->tp_dict, "__annotate__") != nullptr ||
                  PyDict_GetItemString(tp->tp_dict, "__annotate_func__") != nullptr;
    }
    if (has_ann) {
        if (PyObject* ann = rt::get_annotations_forwardref(reinterpret_cast<PyObject*>(tp))) {
            if (PyObject* h = PyDict_GetItemWithError(ann, attr_name)) {
                ParamHint ph = rt::classify_hint_obj(h);
                Py_DECREF(ann);
                if (ph.kind == HintKind::Float64) return {ValType::Float64, nullptr};
                if (ph.kind == HintKind::Int64)   return {ValType::Int64, nullptr};
                if (ph.kind == HintKind::Bool)    return {ValType::Bool, nullptr};
                if (ph.kind == HintKind::ExactClass) return {ValType::PyObj, ph.cls};
            } else { PyErr_Clear(); Py_DECREF(ann); }
        }
    }
    // 2. Scan class method STORE_ATTR sites via single-authority EXTENDED_ARG decoder
    if (!tp->tp_dict || !PyDict_Check(tp->tp_dict)) return {};
    Py_ssize_t pos = 0; PyObject *mk = nullptr, *mv = nullptr;
    bool si = false, sf = false, sb = false;
    while (PyDict_Next(tp->tp_dict, &pos, &mk, &mv)) {
        if (!PyFunction_Check(mv)) continue;
        auto* mfn = reinterpret_cast<PyFunctionObject*>(mv);
        auto* co = reinterpret_cast<PyCodeObject*>(mfn->func_code);
        const std::vector<ParamHint> mhints = extract_param_hints(mfn, co);
        uint8_t p1 = 0, p2 = 0, p3 = 0, r1 = 0, r2 = 0; int a1 = 0, a2 = 0, a3 = 0;
        rt::for_each_bytecode(co, [&](const rt::DecodedBc& ins) {
            const uint8_t b = ins.base_op, rb = ins.raw_op; const int a = ins.arg;
            if (b == STORE_ATTR && a < PyTuple_GET_SIZE(co->co_names) &&
                PyUnicode_Compare(PyTuple_GET_ITEM(co->co_names, a), attr_name) == 0) {
                if (p1 == LOAD_FAST_LOAD_FAST || p1 == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
                    int vslot = (a1 >> 4) & 0xF;
                    if (vslot >= 0 && vslot < int(mhints.size())) {
                        if (mhints[size_t(vslot)].kind == HintKind::Float64) sf = true;
                        else if (mhints[size_t(vslot)].kind == HintKind::Int64) si = true;
                        else if (mhints[size_t(vslot)].kind == HintKind::Bool) sb = true;
                    }
                } else {
                    const bool skip_self = (p1 == LOAD_FAST || p1 == LOAD_FAST_BORROW || p1 == SWAP);
                    uint8_t sop = skip_self ? p2 : p1;
                    uint8_t srop = skip_self ? r2 : r1;
                    int sa = skip_self ? a2 : a1;
                    uint8_t prev_op = skip_self ? p3 : p2;
                    int prev_a = skip_self ? a3 : a2;
                    if (sop == LOAD_SMALL_INT) si = true;
                    else if (sop == BINARY_OP) {
                        if (srop == BINARY_OP_ADD_FLOAT || srop == BINARY_OP_SUBTRACT_FLOAT || srop == BINARY_OP_MULTIPLY_FLOAT || sa == 11 || sa == 24) sf = true;
                        else if (srop == BINARY_OP_ADD_INT || srop == BINARY_OP_SUBTRACT_INT || srop == BINARY_OP_MULTIPLY_INT ||
                                 sa == 1 || sa == 2 || sa == 3 || sa == 6 || sa == 7 || sa == 9 || sa == 12 || sa == 19 ||
                                 prev_op == LOAD_SMALL_INT) si = true;
                        else if (prev_op == LOAD_CONST && prev_a < PyTuple_GET_SIZE(co->co_consts)) {
                            PyObject* pc = PyTuple_GET_ITEM(co->co_consts, prev_a);
                            if (PyFloat_CheckExact(pc)) sf = true;
                            else if (PyLong_CheckExact(pc) && !PyBool_Check(pc)) si = true;
                        }
                    } else if ((sop == LOAD_FAST || sop == LOAD_FAST_BORROW) && sa >= 0 && sa < int(mhints.size())) {
                        if (mhints[size_t(sa)].kind == HintKind::Float64) sf = true;
                        else if (mhints[size_t(sa)].kind == HintKind::Int64) si = true;
                        else if (mhints[size_t(sa)].kind == HintKind::Bool) sb = true;
                    } else if (sop == LOAD_CONST && sa < PyTuple_GET_SIZE(co->co_consts)) {
                        PyObject* c = PyTuple_GET_ITEM(co->co_consts, sa);
                        if (PyBool_Check(c)) sb = true;
                        else if (PyFloat_CheckExact(c)) sf = true;
                        else if (PyLong_CheckExact(c)) si = true;
                    }
                }
            }
            p3 = p2; a3 = a2; p2 = p1; r2 = r1; a2 = a1; p1 = b; r1 = rb; a1 = a;
            return true;
        });
    }
    if (sf && !si && !sb) return {ValType::Float64, nullptr};
    if (sb && !si && !sf) return {ValType::Bool, nullptr};
    if (si && !sf && !sb) return {ValType::Int64, nullptr};
    return {};
}

enum class LibmId : uint8_t { None = 0, Sin, Cos, Sqrt, Exp, Log, Fabs, Tan, Floor, Ceil, Pow, Hypot, Atan2 };
inline LibmId identify_libm(PyObject* obj, int& arity) noexcept {
    if (!PyCFunction_Check(obj)) return LibmId::None;
    auto* cf = reinterpret_cast<PyCFunctionObject*>(obj);
    PyObject* mod = cf->m_module;
    if (!mod || !PyUnicode_Check(mod) || PyUnicode_CompareWithASCIIString(mod, "math") != 0) {
        if (!cf->m_self || !PyModule_Check(cf->m_self) || std::strcmp(PyModule_GetName(cf->m_self), "math") != 0) { PyErr_Clear(); return LibmId::None; }
    }
    const char* n = cf->m_ml->ml_name;
    arity = 1;
    if (!std::strcmp(n, "sin"))   return LibmId::Sin;   if (!std::strcmp(n, "cos"))   return LibmId::Cos;
    if (!std::strcmp(n, "sqrt"))  return LibmId::Sqrt;  if (!std::strcmp(n, "exp"))   return LibmId::Exp;
    if (!std::strcmp(n, "log"))   return LibmId::Log;   if (!std::strcmp(n, "tan"))   return LibmId::Tan;
    if (!std::strcmp(n, "fabs"))  return LibmId::Fabs;  if (!std::strcmp(n, "floor")) return LibmId::Floor;
    if (!std::strcmp(n, "ceil"))  return LibmId::Ceil;
    arity = 2;
    if (!std::strcmp(n, "pow"))   return LibmId::Pow;   if (!std::strcmp(n, "hypot")) return LibmId::Hypot;
    if (!std::strcmp(n, "atan2")) return LibmId::Atan2;
    return LibmId::None;
}

inline bool is_inlineable_callee_shape(PyFunctionObject* fn, PyCodeObject* co, int next_depth) noexcept {
    if (!fn || !co || next_depth >= 4 || !fn->func_globals || !PyDict_CheckExact(fn->func_globals)) return false;
    if (co->co_kwonlyargcount != 0 || co->co_nfreevars > 0 || co->co_ncellvars > 0) return false;
    if (co->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) return false;
    if (Py_SIZE(co) > 450) return false;
    return rt::for_each_bytecode(co, [](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        return !(b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT ||
                 b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE || b == SEND ||
                 b == IMPORT_NAME || b == DELETE_SUBSCR || b == DELETE_ATTR || b == DELETE_FAST ||
                 b == LOAD_DEREF || b == STORE_DEREF || b == DELETE_DEREF);
    });
}

inline void scan_mutations(
    PyFunctionObject* fn, int depth, std::unordered_set<std::string>& mut_attrs,
    std::vector<bool>& mut_params, bool& has_self_rec,
    PyTypeObject* self_tp = nullptr, bool* out_has_external_call = nullptr) noexcept {
    if (!fn || depth > 3) {
        if (out_has_external_call) *out_has_external_call = true;
        return;
    }
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    uint8_t pb = 0; int pa = 0;
    std::vector<bool> call_safe_stk;
    call_safe_stk.reserve(8);
    rt::for_each_bytecode(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op; const int a = ins.arg;
        if (b == STORE_ATTR && a < PyTuple_GET_SIZE(co->co_names))
            if (const char* s = PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, a))) mut_attrs.insert(s);
        if (depth == 0) {
            if (b == STORE_SUBSCR && (pb == LOAD_FAST_LOAD_FAST || pb == LOAD_FAST_BORROW_LOAD_FAST_BORROW)) {
                int cs = (pa >> 4) & 0xF; if (cs < int(mut_params.size())) mut_params[size_t(cs)] = true;
            }
            if (b == LOAD_ATTR && (pb == LOAD_FAST || pb == LOAD_FAST_BORROW) && pa < int(mut_params.size()) && (a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                const char* m = PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, a >> 1));
                if (m && (!std::strcmp(m, "sort") || !std::strcmp(m, "append") || !std::strcmp(m, "pop") || !std::strcmp(m, "insert") || !std::strcmp(m, "extend")))
                    mut_params[size_t(pa)] = true;
            }
        }
        if (b == LOAD_ATTR && (a & 1) && (a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
            PyObject* mnm = PyTuple_GET_ITEM(co->co_names, a >> 1);
            if (depth == 0 && co->co_name && PyUnicode_Compare(mnm, co->co_name) == 0) {
                has_self_rec = true;
            }
            bool safe = false;
            if (self_tp && (pb == LOAD_FAST || pb == LOAD_FAST_BORROW) && pa == 0) {
                PyObject* md = _PyType_Lookup(self_tp, mnm);
                if (md && PyFunction_Check(md)) {
                    auto* mfn = reinterpret_cast<PyFunctionObject*>(md);
                    auto* mco = reinterpret_cast<PyCodeObject*>(mfn->func_code);
                    if (md == reinterpret_cast<PyObject*>(fn)) {
                        has_self_rec = true;
                        if (out_has_external_call) *out_has_external_call = true;
                    } else if (is_inlineable_callee_shape(mfn, mco, depth + 1)) {
                        safe = true;
                        scan_mutations(mfn, depth + 1, mut_attrs, mut_params, has_self_rec, self_tp, out_has_external_call);
                    } else {
                        if (out_has_external_call) *out_has_external_call = true;
                    }
                }
            } else if (const char* ms = PyUnicode_AsUTF8(mnm)) {
                if (!std::strcmp(ms, "append") || !std::strcmp(ms, "sin") || !std::strcmp(ms, "cos") ||
                    !std::strcmp(ms, "sqrt") || !std::strcmp(ms, "exp") || !std::strcmp(ms, "log") ||
                    !std::strcmp(ms, "fabs") || !std::strcmp(ms, "pow"))
                    safe = true;
            }
            call_safe_stk.push_back(safe);
        } else if (b == LOAD_GLOBAL && (a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
            PyObject* nm = PyTuple_GET_ITEM(co->co_names, a >> 1);
            bool safe = false;
            if (const char* gn = PyUnicode_AsUTF8(nm)) {
                if (!std::strcmp(gn, "range") || !std::strcmp(gn, "len") || !std::strcmp(gn, "abs") ||
                    !std::strcmp(gn, "min") || !std::strcmp(gn, "max") || !std::strcmp(gn, "int") ||
                    !std::strcmp(gn, "float") || !std::strcmp(gn, "bool") || !std::strcmp(gn, "ord") ||
                    !std::strcmp(gn, "enumerate") || !std::strcmp(gn, "isinstance"))
                    safe = true;
            }
            PyObject* g = PyDict_GetItemWithError(fn->func_globals, nm);
            PyErr_Clear();
            int ar = 0;
            if (g && identify_libm(g, ar) != LibmId::None) safe = true;
            if (g == reinterpret_cast<PyObject*>(fn) && depth == 0) {
                has_self_rec = true;
                safe = true;
            } else if (g && PyFunction_Check(g) && g != reinterpret_cast<PyObject*>(fn)) {
                auto* gfn = reinterpret_cast<PyFunctionObject*>(g);
                auto* gco = reinterpret_cast<PyCodeObject*>(gfn->func_code);
                if (is_inlineable_callee_shape(gfn, gco, depth + 1)) {
                    safe = true;
                    scan_mutations(gfn, depth + 1, mut_attrs, mut_params, has_self_rec, nullptr, out_has_external_call);
                } else {
                    if (out_has_external_call) *out_has_external_call = true;
                }
            }
            if (a & 1) call_safe_stk.push_back(safe);
        } else if (b == PUSH_NULL) {
            call_safe_stk.push_back(false);
        } else if (b == CALL || b == CALL_KW) {
            bool safe = false;
            if (!call_safe_stk.empty()) {
                safe = call_safe_stk.back();
                call_safe_stk.pop_back();
            }
            if (!safe && out_has_external_call) *out_has_external_call = true;
        }
        pb = b; pa = a;
        return true;
    });
}

inline std::vector<bool> prescan_float_accumulators(PyCodeObject* co) {
    const int nloc = co->co_nlocalsplus;
    std::vector<bool> int_st(size_t(nloc), false), flt_op(size_t(nloc), false), int_only(size_t(nloc), false), out(size_t(nloc), false);
    uint8_t p2 = 0, p1 = 0; int pa = 0, ld1 = -1, ld2 = -1; bool uses_flt = false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(co->co_consts); ++i) if (PyFloat_CheckExact(PyTuple_GET_ITEM(co->co_consts, i))) uses_flt = true;
    rt::for_each_bytecode(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op; const int a = ins.arg;
        if (b == BINARY_OP && (a == 11 || a == 24)) uses_flt = true;
        if (b == LOAD_FAST_CHECK && a < nloc) int_only[size_t(a)] = true;
        if (b == BINARY_OP && (a == 1 || a == 2 || a == 3 || a == 6 || a == 7 || a == 9 || a == 12 ||
                               a == 14 || a == 15 || a == 16 || a == 19 || a == 20 || a == 22 || a == 25 || a == 26)) {
            if (ld1 >= 0 && ld1 < nloc) int_only[size_t(ld1)] = true;
            if (a != 26 && ld2 >= 0 && ld2 < nloc) int_only[size_t(ld2)] = true;
        }
        if (b == STORE_FAST && a < nloc) {
            if (p1 == LOAD_SMALL_INT || (p1 == COPY && p2 == LOAD_SMALL_INT)) int_st[size_t(a)] = true;
            if (p1 == BINARY_OP && p2 != LOAD_SMALL_INT && (pa == 13 || pa == 23 || pa == 18 || pa == 24 || pa == 11)) flt_op[size_t(a)] = true;
        } else if (b == STORE_FAST_STORE_FAST) {
            int s0 = (a >> 4) & 0xF, s1 = a & 0xF;
            if (p1 == LOAD_SMALL_INT || (p1 == COPY && p2 == LOAD_SMALL_INT)) {
                if (s0 < nloc) int_st[size_t(s0)] = true;
                if (s1 < nloc) int_st[size_t(s1)] = true;
            }
        }
        ld2 = ld1;
        if (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK) ld1 = a;
        else if (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) { ld2 = (a >> 4) & 0xF; ld1 = a & 0xF; }
        else ld1 = -1;
        p2 = p1; p1 = b; pa = a;
        return true;
    });
    if (uses_flt) for (int k = co->co_argcount; k < nloc; ++k) if (int_st[size_t(k)] && flt_op[size_t(k)] && !int_only[size_t(k)]) out[size_t(k)] = true;
    return out;
}

inline std::string fmt_ssa(size_t idx, const FlatSsaInst& s) {
    std::ostringstream o; o << "#" << idx << " [L" << s.py_line << "] ";
    if (s.op == SsaOp::Label) { o << "L" << s.extra << ":"; return o.str(); }
    if (s.dst != 0xFFFF) o << "%" << s.dst << " = ";
    o << "ssa." << int(s.op);
    if (s.lhs != 0xFFFF) o << " %" << s.lhs;
    if (s.rhs != 0xFFFF) o << ", %" << s.rhs;
    return o.str();
}

} // namespace detail
} // namespace v16::pyjit
