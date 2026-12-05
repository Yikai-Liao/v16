#pragma once

// ============================================================================
// Python 3.15+ Static, PEP 649 Type-Hint & Shape Metadata Analysis
// ============================================================================

#include "py_runtime.hpp"

#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace fulmen::pyjit {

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

struct AttrLayout { bool found = false, is_slot = false; int32_t offset = 0; };

inline AttrLayout resolve_attr_offset(PyTypeObject* tp, PyObject* name) noexcept {
    if (!tp || !name || !PyUnicode_Check(name)) return {};
    PyObject* descr = _PyType_Lookup(tp, name);
    if (descr && Py_TYPE(descr) == &PyMemberDescr_Type) {
        auto* md = reinterpret_cast<PyMemberDescrObject*>(descr);
        if (md->d_common.d_type == tp && md->d_member->type == Py_T_OBJECT_EX)
            return {true, true, int32_t(md->d_member->offset)};
    }
    if ((tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) && (tp->tp_flags & Py_TPFLAGS_HEAPTYPE) && !descr) {
        PyDictKeysObject* dk = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
        if (dk && DK_IS_UNICODE(dk)) {
            PyDictUnicodeEntry* e = DK_UNICODE_ENTRIES(dk);
            for (Py_ssize_t i = 0; i < dk->dk_nentries; ++i)
                if (e[i].me_key && PyUnicode_Compare(e[i].me_key, name) == 0)
                    return {true, false, int32_t(tp->tp_basicsize + offsetof(PyDictValues, values) + i * sizeof(PyObject*))};
        }
    }
    return {};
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
    if (tp->tp_itemsize != 0 || tp->tp_basicsize < 24 || tp->tp_basicsize > 80 || ((tp->tp_basicsize - 16) % 8 != 0)) return false;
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

enum class ArrKind : uint8_t { None = 0, F64 = 1, I32 = 2, U8 = 3 };
struct AttrHint { ValType vt = ValType::PyObj; ArrKind ak = ArrKind::None; PyTypeObject* cls = nullptr; };

inline AttrHint infer_class_attr_hint(PyTypeObject* tp, PyObject* attr_name) noexcept {
    if (!tp) return {};
    // 1. Check PEP 649 class annotations (e.g. `@dataclass` or typed class fields)
    if (PyObject* ann = rt::get_annotations_forwardref(reinterpret_cast<PyObject*>(tp))) {
        if (PyObject* h = PyDict_GetItemWithError(ann, attr_name)) {
            ParamHint ph = rt::classify_hint_obj(h);
            Py_DECREF(ann);
            if (ph.kind == HintKind::Float64) return {ValType::Float64, ArrKind::None, nullptr};
            if (ph.kind == HintKind::Int64)   return {ValType::Int64, ArrKind::None, nullptr};
            if (ph.kind == HintKind::Bool)    return {ValType::Bool, ArrKind::None, nullptr};
            if (ph.kind == HintKind::ExactClass) return {ValType::PyObj, ArrKind::None, ph.cls};
        } else { PyErr_Clear(); Py_DECREF(ann); }
    }
    // 2. Scan class method STORE_ATTR sites
    if (!tp->tp_dict || !PyDict_Check(tp->tp_dict)) return {};
    Py_ssize_t pos = 0; PyObject *mk = nullptr, *mv = nullptr;
    bool si = false, sf = false, sb = false, sad = false;
    while (PyDict_Next(tp->tp_dict, &pos, &mk, &mv)) {
        if (!PyFunction_Check(mv)) continue;
        auto* mfn = reinterpret_cast<PyFunctionObject*>(mv);
        auto* co = reinterpret_cast<PyCodeObject*>(mfn->func_code);
        const std::vector<ParamHint> mhints = extract_param_hints(mfn, co);
        _Py_CODEUNIT* bc = _PyCode_CODE(co);
        uint8_t p1 = 0, p2 = 0; int a1 = 0, a2 = 0; bool saw_d = false;
        for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
            uint8_t b = _PyOpcode_Deopt[bc[pc].op.code]; int a = bc[pc].op.arg;
            if (b == LOAD_CONST) { PyObject* c = PyTuple_GET_ITEM(co->co_consts, a); if (PyUnicode_Check(c) && !PyUnicode_CompareWithASCIIString(c, "d")) saw_d = true; }
            if (b == STORE_ATTR && PyUnicode_Compare(PyTuple_GET_ITEM(co->co_names, a), attr_name) == 0) {
                if (p1 == LOAD_FAST_LOAD_FAST || p1 == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
                    int vslot = (a1 >> 4) & 0xF;
                    if (vslot >= 0 && vslot < int(mhints.size())) {
                        if (mhints[size_t(vslot)].kind == HintKind::Float64) sf = true;
                        else if (mhints[size_t(vslot)].kind == HintKind::Int64) si = true;
                        else if (mhints[size_t(vslot)].kind == HintKind::Bool) sb = true;
                    }
                } else {
                    uint8_t sop = (p1 == LOAD_FAST || p1 == LOAD_FAST_BORROW) ? p2 : p1;
                    int sa = (p1 == LOAD_FAST || p1 == LOAD_FAST_BORROW) ? a2 : a1;
                    if (sop == LOAD_SMALL_INT) si = true;
                    else if ((sop == LOAD_FAST || sop == LOAD_FAST_BORROW) && sa >= 0 && sa < int(mhints.size())) {
                        if (mhints[size_t(sa)].kind == HintKind::Float64) sf = true;
                        else if (mhints[size_t(sa)].kind == HintKind::Int64) si = true;
                        else if (mhints[size_t(sa)].kind == HintKind::Bool) sb = true;
                    } else if (sop == LOAD_CONST) {
                        PyObject* c = PyTuple_GET_ITEM(co->co_consts, sa);
                        if (PyBool_Check(c)) sb = true;
                        else if (PyFloat_CheckExact(c)) sf = true;
                        else if (PyLong_CheckExact(c)) si = true;
                    } else if (saw_d && sop == BINARY_OP && sa == 5) sad = true;
                }
            }
            p2 = p1; a2 = a1; p1 = b; a1 = a;
            pc += 1 + _PyOpcode_Caches[b];
        }
    }
    if (sad) return {ValType::PyObj, ArrKind::F64, nullptr};
    if (sf)  return {ValType::Float64, ArrKind::None, nullptr};
    if (sb && !si) return {ValType::Bool, ArrKind::None, nullptr};
    if (si)  return {ValType::Int64, ArrKind::None, nullptr};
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

inline void scan_mutations(PyFunctionObject* fn, int depth, std::unordered_set<std::string>& mut_attrs, std::vector<bool>& mut_params, bool& has_self_rec) noexcept {
    if (!fn || depth > 3) return;
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    _Py_CODEUNIT* bc = _PyCode_CODE(co); uint8_t pb = 0; int pa = 0;
    for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
        uint8_t b = _PyOpcode_Deopt[bc[pc].op.code]; int a = bc[pc].op.arg;
        if (b == STORE_ATTR) if (const char* s = PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, a))) mut_attrs.insert(s);
        if (depth == 0) {
            if (b == STORE_SUBSCR && (pb == LOAD_FAST_LOAD_FAST || pb == LOAD_FAST_BORROW_LOAD_FAST_BORROW)) {
                int cs = (pa >> 4) & 0xF; if (cs < int(mut_params.size())) mut_params[size_t(cs)] = true;
            }
            if (b == LOAD_ATTR && (pb == LOAD_FAST || pb == LOAD_FAST_BORROW) && pa < int(mut_params.size())) {
                const char* m = PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, a >> 1));
                if (m && (!std::strcmp(m, "sort") || !std::strcmp(m, "append") || !std::strcmp(m, "pop") || !std::strcmp(m, "insert") || !std::strcmp(m, "extend")))
                    mut_params[size_t(pa)] = true;
            }
        }
        if (b == LOAD_GLOBAL) {
            PyObject* g = PyDict_GetItemWithError(fn->func_globals, PyTuple_GET_ITEM(co->co_names, a >> 1));
            if (g == reinterpret_cast<PyObject*>(fn) && depth == 0) has_self_rec = true;
            else if (g && PyFunction_Check(g) && g != reinterpret_cast<PyObject*>(fn))
                scan_mutations(reinterpret_cast<PyFunctionObject*>(g), depth + 1, mut_attrs, mut_params, has_self_rec);
        }
        pb = b; pa = a; pc += 1 + _PyOpcode_Caches[b];
    }
}

inline std::vector<bool> prescan_float_accumulators(PyCodeObject* co) {
    const int nloc = co->co_nlocalsplus;
    std::vector<bool> int_st(size_t(nloc), false), flt_op(size_t(nloc), false), int_only(size_t(nloc), false), out(size_t(nloc), false);
    _Py_CODEUNIT* bc = _PyCode_CODE(co);
    uint8_t p2 = 0, p1 = 0; int pa = 0, ld1 = -1, ld2 = -1; bool uses_flt = false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(co->co_consts); ++i) if (PyFloat_CheckExact(PyTuple_GET_ITEM(co->co_consts, i))) uses_flt = true;
    for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
        uint8_t b = _PyOpcode_Deopt[bc[pc].op.code]; int a = bc[pc].op.arg;
        if ((b == BINARY_OP && (a == 11 || a == 24)) || b == CALL) uses_flt = true;
        if (b == BINARY_OP && (a == 1 || a == 2 || a == 3 || a == 6 || a == 7 || a == 9 || a == 12 ||
                               a == 14 || a == 15 || a == 16 || a == 19 || a == 20 || a == 22 || a == 25 || a == 26)) {
            if (ld1 >= 0 && ld1 < nloc) int_only[size_t(ld1)] = true;
            if (a != 26 && ld2 >= 0 && ld2 < nloc) int_only[size_t(ld2)] = true;
        }
        if (b == STORE_FAST && a < nloc) {
            if (p1 == LOAD_SMALL_INT) int_st[size_t(a)] = true;
            if (p1 == BINARY_OP && p2 != LOAD_SMALL_INT && (pa == 13 || pa == 23 || pa == 18 || pa == 24 || pa == 11)) flt_op[size_t(a)] = true;
        }
        ld2 = ld1;
        if (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK) ld1 = a;
        else if (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) { ld2 = (a >> 4) & 0xF; ld1 = a & 0xF; }
        else ld1 = -1;
        p2 = p1; p1 = b; pa = a; pc += 1 + _PyOpcode_Caches[b];
    }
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
} // namespace fulmen::pyjit
