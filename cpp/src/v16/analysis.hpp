#pragma once

// ============================================================================
// Python 3.15+ Static, PEP 649 Type-Hint & Shape Metadata Analysis
// ============================================================================

#include "py_runtime.hpp"
#include "substrate/compile_arena.hpp"
#include "v16/watcher_graph.hpp"

#include <cstdio>

namespace v16 {

inline ParamHints extract_param_hints(
    PyFunctionObject* fn, PyCodeObject* co, uint64_t trusted_hint_mask) noexcept {
    ParamHints out{};
    if (!fn || !co) return out;
    const int n = std::min<int>(co->co_argcount, int(ParamHints::kMax));
    out.count = size_t(std::max<int>(n, 0));
    if (n <= 0 || trusted_hint_mask == 0ULL) return out;

    PyObject* ann = nullptr;
    bool has_ann_fn = false;
    bool has_non_exact_ann = false;
    Py_BEGIN_CRITICAL_SECTION(fn);
    has_ann_fn = (fn->func_annotate != nullptr);
    if (fn->func_annotations) {
        if (PyDict_CheckExact(fn->func_annotations)) {
            ann = Py_NewRef(fn->func_annotations);
        } else {
            has_non_exact_ann = true;
        }
    }
    Py_END_CRITICAL_SECTION();

    if (!ann || (PyDict_Size(ann) == 0 && has_ann_fn)) {
        Py_XDECREF(ann);
        ann = nullptr;
        if (!has_ann_fn && !has_non_exact_ann) return out;
        ann = rt::get_annotations_forwardref(reinterpret_cast<PyObject*>(fn));
        if (!ann) return out;
    }
    if (PyDict_Size(ann) == 0) {
        Py_DECREF(ann);
        return out;
    }

    for (int i = 0; i < n; ++i) {
        if (((trusted_hint_mask >> static_cast<unsigned>(i)) & 1ULL) == 0ULL) continue;
        PyObject* nm = PyTuple_GET_ITEM(co->co_localsplusnames, i);
        PyObject* h = nullptr;
        const int rc = PyDict_GetItemRef(ann, nm, &h);
        if (rc > 0 && h) {
            out[size_t(i)] = rt::classify_hint_obj(h);
            Py_DECREF(h);
        } else if (rc < 0) {
            PyErr_Clear();
        }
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
    if (tp && (tp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
        !WatcherGraph::instance().watch_before_read_type(tp)) {
        return {};
    }
    const auto p = rt::resolve_pic_attr_layout(tp, name);
    return {p.found, p.is_slot, p.can_store, p.slot_idx, p.offset};
}

inline PyObject* peek_live_attr_value(PyObject* inst, const AttrLayout& lay) noexcept {
    if (!inst || !lay.found) return nullptr;
    const char* base = reinterpret_cast<const char*>(inst);
    if (!lay.is_slot) {
        const uint8_t valid = *reinterpret_cast<const uint8_t*>(base + Py_TYPE(inst)->tp_basicsize + abi::PYDICTV_VALID_OFF);
        if (!valid) return nullptr;
    }
    return *reinterpret_cast<PyObject* const*>(base + lay.offset);
}

inline bool check_fixed_slot_class(PyTypeObject* tp, int& out_k) noexcept {
    if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) || (tp->tp_flags & Py_TPFLAGS_INLINE_VALUES)) return false;
    if (tp->tp_itemsize != 0 || tp->tp_basicsize < abi::PYOBJECT_SIZE + 8 ||
        tp->tp_basicsize > abi::PYOBJECT_SIZE + 128 || ((tp->tp_basicsize - abi::PYOBJECT_SIZE) % 8 != 0)) {
        return false;
    }
    const int k = int((tp->tp_basicsize - abi::PYOBJECT_SIZE) / 8);
    if (!tp->tp_dict || !PyDict_Check(tp->tp_dict)) return false;
    if (PyUnstable_Type_AssignVersionTag(tp) == 0) return false;
    int cnt = 0; Py_ssize_t pos = 0; PyObject *key = nullptr, *val = nullptr;
    while (PyDict_Next(tp->tp_dict, &pos, &key, &val)) {
        if (Py_TYPE(val) == &PyMemberDescr_Type) {
            auto* md = reinterpret_cast<PyMemberDescrObject*>(val);
            int idx = int((md->d_member->offset - abi::PYOBJECT_SIZE) / 8);
            if (md->d_member->type != Py_T_OBJECT_EX || idx < 0 || idx >= k) return false;
            ++cnt;
        }
    }
    if (cnt != k) return false;
    out_k = k; return true;
}

struct AttrHint { ValType vt = ValType::PyObj; PyTypeObject* cls = nullptr; };

inline AttrHint infer_class_attr_hint(PyTypeObject* tp, PyObject* attr_name) noexcept {
    if (!tp || !tp->tp_dict || !PyDict_Check(tp->tp_dict)) return {};
    if (PyUnstable_Type_AssignVersionTag(tp) == 0) return {};
    if ((tp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
        !WatcherGraph::instance().watch_before_read_type(tp)) {
        return {};
    }
    // 1. Check PEP 649 class annotations (e.g. `@dataclass` or typed class fields)
    // Only invoke `get_annotations_forwardref` if the type's dict actually declares annotations;
    // calling `annotationlib.get_annotations(tp)` unconditionally mutates `tp_version_tag`!
    PyObject* direct_ann = nullptr;
    bool has_lazy_ann = false;
    {
        PyObject* tmp = nullptr;
        const int rc_a = PyDict_GetItemStringRef(tp->tp_dict, "__annotations__", &tmp);
        if (rc_a > 0 && tmp) {
            if (PyDict_CheckExact(tmp)) direct_ann = tmp;
            else { Py_DECREF(tmp); has_lazy_ann = true; }
        } else if (rc_a < 0) {
            PyErr_Clear();
        }
        if (!direct_ann || PyDict_Size(direct_ann) == 0) {
            PyObject* a1 = nullptr;
            const int rc1 = PyDict_GetItemStringRef(tp->tp_dict, "__annotate__", &a1);
            if (rc1 > 0) { has_lazy_ann = true; Py_DECREF(a1); }
            else if (rc1 < 0) PyErr_Clear();
            if (!has_lazy_ann) {
                PyObject* a2 = nullptr;
                const int rc2 = PyDict_GetItemStringRef(tp->tp_dict, "__annotate_func__", &a2);
                if (rc2 > 0) { has_lazy_ann = true; Py_DECREF(a2); }
                else if (rc2 < 0) PyErr_Clear();
            }
        }
    }
    PyObject* ann = direct_ann;
    if ((!ann || PyDict_Size(ann) == 0) && has_lazy_ann) {
        Py_XDECREF(ann);
        ann = rt::get_annotations_forwardref(reinterpret_cast<PyObject*>(tp));
    }
    if (ann) {
        PyObject* h = nullptr;
        const int rc = PyDict_GetItemRef(ann, attr_name, &h);
        if (rc > 0 && h) {
            ParamHint ph = rt::classify_hint_obj(h);
            Py_DECREF(h);
            Py_DECREF(ann);
            if (ph.kind == HintKind::Float64) return {ValType::Float64, nullptr};
            if (ph.kind == HintKind::Int64)   return {ValType::Int64, nullptr};
            if (ph.kind == HintKind::Bool)    return {ValType::Bool, nullptr};
            if (ph.kind == HintKind::ExactClass) return {ValType::PyObj, ph.cls};
        } else {
            if (rc < 0) PyErr_Clear();
            Py_DECREF(ann);
        }
    }
    // 2. Scan class method STORE_ATTR sites via single-authority EXTENDED_ARG decoder
    // Snapshot strong refs under tp_dict critical section before reading hints (3.15t-safe).
    PyFunctionObject* methods[64];
    size_t n_methods = 0;
    Py_BEGIN_CRITICAL_SECTION(tp->tp_dict);
    Py_ssize_t pos = 0; PyObject *mk = nullptr, *mv = nullptr;
    while (n_methods < 64 && PyDict_Next(tp->tp_dict, &pos, &mk, &mv)) {
        if (PyFunction_Check(mv)) {
            methods[n_methods++] = reinterpret_cast<PyFunctionObject*>(Py_NewRef(mv));
        }
    }
    Py_END_CRITICAL_SECTION();

    bool si = false, sf = false, sb = false;
    for (size_t mi = 0; mi < n_methods; ++mi) {
        PyFunctionObject* mfn = methods[mi];
        auto* co = reinterpret_cast<PyCodeObject*>(mfn->func_code);
        const ParamHints mhints = extract_param_hints(mfn, co);
        uint8_t p1 = 0, p2 = 0, p3 = 0, r1 = 0, r2 = 0; int a1 = 0, a2 = 0, a3 = 0;
        rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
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
                        const bool is_mul_op = (sa == 5 || sa == 18);
                        if (srop == BINARY_OP_ADD_FLOAT || srop == BINARY_OP_SUBTRACT_FLOAT || srop == BINARY_OP_MULTIPLY_FLOAT || sa == 11 || sa == 24) sf = true;
                        else if (srop == BINARY_OP_ADD_INT || srop == BINARY_OP_SUBTRACT_INT || srop == BINARY_OP_MULTIPLY_INT ||
                                 sa == 1 || sa == 2 || sa == 3 || sa == 6 || sa == 7 || sa == 9 || sa == 12 || sa == 19 ||
                                 (prev_op == LOAD_SMALL_INT && !is_mul_op)) si = true;
                        else if (prev_op == LOAD_CONST && prev_a < PyTuple_GET_SIZE(co->co_consts)) {
                            PyObject* pc = PyTuple_GET_ITEM(co->co_consts, prev_a);
                            if (PyFloat_CheckExact(pc)) sf = true;
                            else if (!is_mul_op && PyLong_CheckExact(pc) && !PyBool_Check(pc)) si = true;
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
        Py_DECREF(mfn);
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
    v16::substrate::CompileArena& arena,
    PyFunctionObject* fn, int depth, v16::substrate::ArenaHashSet<std::string_view>& mut_attrs,
    v16::substrate::ArenaVec<uint8_t>& mut_params, bool& has_self_rec,
    PyTypeObject* self_tp = nullptr, bool* out_has_external_call = nullptr) noexcept {
    if (!fn || depth > 3) {
        if (out_has_external_call) *out_has_external_call = true;
        return;
    }
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    uint8_t pb = 0; int pa = 0;
    uint8_t call_safe_stk[64];
    int call_safe_sp = 0;
    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op; const int a = ins.arg;
        if (b == STORE_ATTR && a < PyTuple_GET_SIZE(co->co_names)) {
            const std::string_view sv = rt::py_unicode_sv(PyTuple_GET_ITEM(co->co_names, a));
            if (!sv.empty()) {
                if (depth > 0) {
                    if (const char* dup = arena.dup_cstr(sv)) (void)mut_attrs.insert(std::string_view(dup, sv.size()));
                } else {
                    (void)mut_attrs.insert(sv);
                }
            }
        }
        if (depth == 0) {
            if (b == STORE_SUBSCR && (pb == LOAD_FAST_LOAD_FAST || pb == LOAD_FAST_BORROW_LOAD_FAST_BORROW)) {
                int cs = (pa >> 4) & 0xF; if (cs < int(mut_params.size())) mut_params[size_t(cs)] = 1;
            }
            if (b == LOAD_ATTR && (pb == LOAD_FAST || pb == LOAD_FAST_BORROW) && pa < int(mut_params.size()) && (a >> 1) < PyTuple_GET_SIZE(co->co_names)) {
                const char* m = PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, a >> 1));
                if (m && (!std::strcmp(m, "sort") || !std::strcmp(m, "append") || !std::strcmp(m, "pop") || !std::strcmp(m, "insert") || !std::strcmp(m, "extend")))
                    mut_params[size_t(pa)] = 1;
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
                        scan_mutations(arena, mfn, depth + 1, mut_attrs, mut_params, has_self_rec, self_tp, out_has_external_call);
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
            if (call_safe_sp < 64) call_safe_stk[call_safe_sp++] = safe ? 1u : 0u;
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
            PyObject* g = nullptr;
            if (fn->func_globals && PyDict_CheckExact(fn->func_globals)) {
                Py_BEGIN_CRITICAL_SECTION(fn->func_globals);
                if (PyDict_GetItemRef(fn->func_globals, nm, &g) < 0) {
                    PyErr_Clear();
                    g = nullptr;
                }
                Py_END_CRITICAL_SECTION();
            }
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
                    scan_mutations(arena, gfn, depth + 1, mut_attrs, mut_params, has_self_rec, nullptr, out_has_external_call);
                } else {
                    if (out_has_external_call) *out_has_external_call = true;
                }
            }
            Py_XDECREF(g);
            if ((a & 1) && call_safe_sp < 64) call_safe_stk[call_safe_sp++] = safe ? 1u : 0u;
        } else if (b == PUSH_NULL) {
            if (call_safe_sp < 64) call_safe_stk[call_safe_sp++] = 0u;
        } else if (b == CALL || b == CALL_KW) {
            bool safe = false;
            if (call_safe_sp > 0) {
                safe = (call_safe_stk[--call_safe_sp] != 0);
            }
            if (!safe && out_has_external_call) *out_has_external_call = true;
        }
        pb = b; pa = a;
        return true;
    });
}

inline v16::substrate::ArenaVec<uint8_t> prescan_float_accumulators(
    v16::substrate::CompileArena& arena, PyCodeObject* co) noexcept {
    const int nloc = co->co_nlocalsplus;
    v16::substrate::ArenaVec<uint8_t> out(arena);
    if (nloc <= 0 || !out.resize_zeroed(size_t(nloc))) return out;
    v16::substrate::ArenaVec<uint8_t> int_st(arena), flt_op(arena), int_only(arena);
    if (!int_st.resize_zeroed(size_t(nloc)) || !flt_op.resize_zeroed(size_t(nloc)) || !int_only.resize_zeroed(size_t(nloc))) {
        return out;
    }
    uint8_t p2 = 0, p1 = 0; int pa = 0, ld1 = -1, ld2 = -1; bool uses_flt = false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(co->co_consts); ++i) if (PyFloat_CheckExact(PyTuple_GET_ITEM(co->co_consts, i))) uses_flt = true;
    rt::for_each_bytecode<false>(co, [&](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op; const int a = ins.arg;
        if (b == BINARY_OP && (a == 11 || a == 24)) uses_flt = true;
        if (b == LOAD_FAST_CHECK && a < nloc) int_only[size_t(a)] = 1;
        if (b == BINARY_OP && (a == 1 || a == 2 || a == 3 || a == 6 || a == 7 || a == 9 || a == 12 ||
                               a == 14 || a == 15 || a == 16 || a == 19 || a == 20 || a == 22 || a == 25 || a == 26)) {
            if (ld1 >= 0 && ld1 < nloc) int_only[size_t(ld1)] = 1;
            if (a != 26 && ld2 >= 0 && ld2 < nloc) int_only[size_t(ld2)] = 1;
        }
        if (b == STORE_FAST && a < nloc) {
            if (p1 == LOAD_SMALL_INT || (p1 == COPY && p2 == LOAD_SMALL_INT)) int_st[size_t(a)] = 1;
            if (p1 == BINARY_OP && p2 != LOAD_SMALL_INT && (pa == 13 || pa == 23 || pa == 18 || pa == 24 || pa == 11)) flt_op[size_t(a)] = 1;
        } else if (b == STORE_FAST_STORE_FAST) {
            int s0 = (a >> 4) & 0xF, s1 = a & 0xF;
            if (p1 == LOAD_SMALL_INT || (p1 == COPY && p2 == LOAD_SMALL_INT)) {
                if (s0 < nloc) int_st[size_t(s0)] = 1;
                if (s1 < nloc) int_st[size_t(s1)] = 1;
            }
        }
        ld2 = ld1;
        if (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK) ld1 = a;
        else if (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) { ld2 = (a >> 4) & 0xF; ld1 = a & 0xF; }
        else ld1 = -1;
        p2 = p1; p1 = b; pa = a;
        return true;
    });
    if (uses_flt) {
        for (int k = co->co_argcount; k < nloc; ++k) {
            if (int_st[size_t(k)] && flt_op[size_t(k)] && !int_only[size_t(k)]) out[size_t(k)] = 1;
        }
    }
    return out;
}

inline std::string fmt_ssa(size_t idx, const FlatSsaInst& s) {
    char buf[128];
    if (s.op == SsaOp::Label) {
        std::snprintf(buf, sizeof(buf), "#%zu [L%u] L%u:", idx, s.py_line, unsigned(s.extra));
        return std::string(buf);
    }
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
