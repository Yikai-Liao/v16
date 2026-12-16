// SPDX-License-Identifier: MIT
#include "runtime/deopt_bridge.hpp"

#include <frameobject.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "lift/py315.hpp"
#include "runtime/island.hpp"
#include "substrate/tile_kernels.hpp"

namespace v16::py {

/// Map a PEP 3118 scalar format character and itemsize to a v16::prim::val_rep byte tag.
uint8_t pep3118_rep_tag(char fmt_ch, Py_ssize_t itemsize) noexcept {
    auto pick = [](Py_ssize_t w, prim::val_rep r8, prim::val_rep r16,
                   prim::val_rep r32, prim::val_rep r64) noexcept -> uint8_t {
        if (w == 1) return static_cast<uint8_t>(r8);
        if (w == 2) return static_cast<uint8_t>(r16);
        if (w == 4) return static_cast<uint8_t>(r32);
        return (w == 8) ? static_cast<uint8_t>(r64) : 0u;
    };
    using R = prim::val_rep;
    switch (fmt_ch) {
        case 'b': return static_cast<uint8_t>(R::i8);
        case 'B': return static_cast<uint8_t>(R::u8);
        case 'h': return pick(itemsize ? itemsize : 2, R::i8, R::i16, R::i32, R::i64);
        case 'H': return pick(itemsize ? itemsize : 2, R::u8, R::u16, R::u32, R::u64);
        case 'i': return pick(itemsize ? itemsize : 4, R::i8, R::i16, R::i32, R::i64);
        case 'I': return pick(itemsize ? itemsize : 4, R::u8, R::u16, R::u32, R::u64);
        case 'l': return pick(itemsize ? itemsize : Py_ssize_t(sizeof(long)),
                              R::i8, R::i16, R::i32, R::i64);
        case 'L': return pick(itemsize ? itemsize : Py_ssize_t(sizeof(unsigned long)),
                              R::u8, R::u16, R::u32, R::u64);
        case 'q': case 'n': return static_cast<uint8_t>(R::i64);
        case 'Q': case 'N': return static_cast<uint8_t>(R::u64);
        case 'f': return (itemsize == 0 || itemsize == 4) ? static_cast<uint8_t>(R::f32) : 0u;
        case 'd': return (itemsize == 0 || itemsize == 8) ? static_cast<uint8_t>(R::f64) : 0u;
        default:  return 0u;
    }
}

/// Parse a PEP 3118 format string (with optional '@', '=', '<' native-endian prefix) to val_rep.
uint8_t parse_pep3118_format(const char* fmt, Py_ssize_t itemsize) noexcept {
    if (fmt == nullptr || fmt[0] == '\0')
        return itemsize == 1 ? static_cast<uint8_t>(prim::val_rep::u8) : 0u;
    const char c0 = fmt[0];
    if (c0 == '>' || c0 == '!' || c0 == '^') return 0u;
    const bool has_mod = (c0 == '@' || c0 == '=' || c0 == '<');
    const char ch = has_mod ? fmt[1] : c0;
    const char tail = has_mod ? fmt[2] : fmt[1];
    return tail == '\0' ? pep3118_rep_tag(ch, itemsize) : 0u;
}

namespace {

thread_local ActiveActivation* tl_top_act = nullptr;

/// Arm unit safepoint flag whenever Python observation or detach becomes active mid-call.
void refresh_safepoint_trip(ActiveActivation& act) noexcept {
    if (act.ud == nullptr || act.fn == nullptr) return;
    PyThreadState* ts = PyThreadState_GetUnchecked();
    auto* co = reinterpret_cast<PyCodeObject*>(act.fn->func_code);
    uintptr_t clean_eb = 0;
    const uintptr_t* eb = island::eval_breaker_address(ts, clean_eb);
    if (act.ud->detached_byte != 0u || island::has_active_observation(ts, co) ||
        (eb != nullptr && *eb != clean_eb)) {
        act.ud->safepoint_trip = 1u;
    }
}

/// Dispatch CPython 3.15 BINARY_OP (0..25) through public PyNumber_* C-API functions.
PyObject* eval_py_binary(int32_t nb_arg, PyObject* lhs, PyObject* rhs) noexcept {
    using BinFn = PyObject* (*)(PyObject*, PyObject*);
    static constexpr BinFn STD_OPS[13] = {
        &PyNumber_Add, &PyNumber_And, &PyNumber_FloorDivide, &PyNumber_Lshift,
        &PyNumber_MatrixMultiply, &PyNumber_Multiply, &PyNumber_Remainder, &PyNumber_Or,
        nullptr, &PyNumber_Rshift, &PyNumber_Subtract, &PyNumber_TrueDivide, &PyNumber_Xor,
    };
    static constexpr BinFn INP_OPS[13] = {
        &PyNumber_InPlaceAdd, &PyNumber_InPlaceAnd, &PyNumber_InPlaceFloorDivide,
        &PyNumber_InPlaceLshift, &PyNumber_InPlaceMatrixMultiply, &PyNumber_InPlaceMultiply,
        &PyNumber_InPlaceRemainder, &PyNumber_InPlaceOr, nullptr, &PyNumber_InPlaceRshift,
        &PyNumber_InPlaceSubtract, &PyNumber_InPlaceTrueDivide, &PyNumber_InPlaceXor,
    };
    if (nb_arg == 26) return PyObject_GetItem(lhs, rhs);
    const bool inp = (nb_arg >= 13 && nb_arg <= 25);
    const int32_t b = inp ? (nb_arg - 13) : nb_arg;
    if (b == 8) return inp ? PyNumber_InPlacePower(lhs, rhs, Py_None)
                           : PyNumber_Power(lhs, rhs, Py_None);
    if (b >= 0 && b < 13 && STD_OPS[b] != nullptr)
        return (inp ? INP_OPS[b] : STD_OPS[b])(lhs, rhs);
    PyErr_SetString(PyExc_SystemError, "unsupported BINARY_OP");
    return nullptr;
}

/// Execute PyObject_Vectorcall safely with PY_VECTORCALL_ARGUMENTS_OFFSET scratch padding.
PyObject* invoke_py_vectorcall(PyObject* fn, PyObject* self_obj, PyObject* const* pos_args,
                               size_t n_pos, PyObject* kwnames) noexcept {
    if (fn == nullptr && self_obj != nullptr) { fn = self_obj; self_obj = nullptr; }
    if (fn == nullptr) return PyErr_SetString(PyExc_SystemError, "null callable"), nullptr;
    const size_t n_kw = (kwnames != nullptr && PyTuple_Check(kwnames))
        ? static_cast<size_t>(PyTuple_GET_SIZE(kwnames)) : 0u;
    PyObject* buf[28]{};
    std::vector<PyObject*> heap_buf;
    PyObject** dst = (n_pos + 3u <= 28u) ? buf : (heap_buf.resize(n_pos + 3u), heap_buf.data());
    dst[1] = self_obj;
    for (size_t i = 0; i < n_pos; ++i) dst[2u + i] = pos_args[i];
    if (self_obj != nullptr)
        return PyObject_Vectorcall(fn, dst + 1u,
                                   (n_pos + 1u - n_kw) | PY_VECTORCALL_ARGUMENTS_OFFSET, kwnames);
    return PyObject_Vectorcall(fn, dst + 2u, (n_pos - n_kw) | PY_VECTORCALL_ARGUMENTS_OFFSET,
                               kwnames);
}

/// Merge kwargs mapping src into dict dst while raising TypeError on duplicate or non-str keys.
int merge_kwargs_strict(PyObject* dst, PyObject* src) noexcept {
    PyObject* it = PyObject_GetIter(src);
    if (it == nullptr) {
        if (PyErr_ExceptionMatches(PyExc_TypeError))
            PyErr_SetString(PyExc_TypeError, "argument after ** must be a mapping");
        return -1;
    }
    while (PyObject* k = PyIter_Next(it)) {
        if (!PyUnicode_Check(k)) {
            PyErr_SetString(PyExc_TypeError, "keywords must be strings");
            Py_DECREF(k);
            Py_DECREF(it);
            return -1;
        }
        if (const int dup = PyDict_Contains(dst, k); dup != 0) {
            if (dup > 0)
                PyErr_Format(PyExc_TypeError, "got multiple values for keyword argument '%U'", k);
            Py_DECREF(k);
            Py_DECREF(it);
            return -1;
        }
        PyObject* v = PyObject_GetItem(src, k);
        const int rc = (v != nullptr) ? PyDict_SetItem(dst, k, v) : -1;
        Py_XDECREF(v);
        Py_DECREF(k);
        if (rc < 0) { Py_DECREF(it); return -1; }
    }
    Py_DECREF(it);
    return PyErr_Occurred() ? -1 : 0;
}

/// Execute one CPython C-API host operation family.
int exec_py_capi(ActiveActivation& act, const HostOpDesc& ho, const uint64_t* args,
                 uint32_t argc, prim::val_rep out_rep, prim::val_slot& out_res) noexcept {
    using namespace host_sub;
    auto obj = [&](uint32_t i) noexcept -> PyObject* {
        return (i < argc) ? reinterpret_cast<PyObject*>(args[i]) : nullptr;
    };
    auto store_bool = [&](bool b) noexcept -> int {
        if (out_rep == prim::val_rep::bool_) return out_res.u64 = b ? 1ULL : 0ULL, 0;
        out_res.obj_ref = reinterpret_cast<uint64_t>(PyBool_FromLong(b ? 1 : 0));
        return out_res.obj_ref != 0ULL ? 0 : -1;
    };
    auto store_obj = [&](PyObject* v) noexcept -> int {
        if (v == nullptr) return -1;
        refresh_safepoint_trip(act);
        if (out_rep == prim::val_rep::void_) return Py_DECREF(v), out_res.u64 = 0ULL, 0;
        if (out_rep == prim::val_rep::bool_) {
            const int truth = PyObject_IsTrue(v);
            Py_DECREF(v);
            return (truth < 0) ? -1 : (out_res.u64 = truth ? 1ULL : 0ULL, 0);
        }
        return out_res.obj_ref = reinterpret_cast<uint64_t>(v), 0;
    };

    struct StealGuard {
        const HostOpDesc& ho;
        const uint64_t*   args;
        uint32_t          argc;
        ~StealGuard() noexcept {
            if (!ho.steals_refs) return;
            for (uint32_t i = 0; i < argc; ++i) {
                if (i >= 32u || ((ho.obj_mask >> i) & 1u) != 0u)
                    Py_XDECREF(reinterpret_cast<PyObject*>(args[i]));
            }
        }
    } steal_guard{ho, args, argc};

    switch (ho.kind) {
        case HostOpKind::DropRef:
            if (!ho.steals_refs) Py_XDECREF(obj(0));
            out_res.u64 = 0ULL;
            return PyErr_Occurred() ? -1 : 0;

        case HostOpKind::Global: {
            PyObject* gdict = act.fn->func_globals;
            if (ho.imm0 == GLOBAL_LOAD) {
                PyObject* val = nullptr;
                const int grc = PyDict_CheckExact(gdict)
                    ? dict_get_item_ref(gdict, ho.obj0, &val)
                    : ((val = PyObject_GetItem(gdict, ho.obj0)) != nullptr ? 1
                       : (PyErr_ExceptionMatches(PyExc_KeyError) ? (PyErr_Clear(), 0) : -1));
                if (grc < 0) return -1;
                if (val == nullptr && act.fn->func_builtins != nullptr) {
                    PyObject* bd = act.fn->func_builtins;
                    if (PyDict_CheckExact(bd)) {
                        if (dict_get_item_ref(bd, ho.obj0, &val) < 0) return -1;
                    } else {
                        val = PyObject_GetItem(bd, ho.obj0);
                        if (val == nullptr && PyErr_ExceptionMatches(PyExc_KeyError)) PyErr_Clear();
                        else if (val == nullptr) return -1;
                    }
                }
                if (val == nullptr) {
                    PyErr_Format(PyExc_NameError, "name '%U' is not defined", ho.obj0);
                    return -1;
                }
                return store_obj(val);
            }
            if (ho.imm0 == GLOBAL_STORE) return PyObject_SetItem(gdict, ho.obj0, obj(0)) < 0 ? -1 : 0;
            if (PyObject_DelItem(gdict, ho.obj0) < 0) {
                if (PyErr_ExceptionMatches(PyExc_KeyError)) {
                    PyErr_Clear();
                    PyErr_Format(PyExc_NameError, "name '%U' is not defined", ho.obj0);
                }
                return -1;
            }
            return 0;
        }

        case HostOpKind::Cell: {
            if (ho.imm0 == CELL_NEW) return store_obj(PyCell_New(obj(0)));
            PyObject* cell = (argc > 0 && obj(0) != nullptr && PyCell_Check(obj(0))) ? obj(0)
                : ((ho.imm1 >= 0 && act.fn->func_closure != nullptr &&
                    ho.imm1 < PyTuple_GET_SIZE(act.fn->func_closure))
                       ? PyTuple_GET_ITEM(act.fn->func_closure, ho.imm1) : nullptr);
            if (cell == nullptr || !PyCell_Check(cell)) {
                PyErr_SetString(PyExc_SystemError, "invalid closure cell");
                return -1;
            }
            if (ho.imm0 == CELL_REF) return store_obj(Py_NewRef(cell));
            if (ho.imm0 == CELL_STORE)
                return PyCell_Set(cell, argc > 1 ? obj(1) : obj(0)) < 0 ? -1 : 0;
            if (ho.imm0 == CELL_DEL) return PyCell_Set(cell, nullptr) < 0 ? -1 : 0;
            PyObject* val = PyCell_Get(cell);
            if (val == nullptr) {
                if (ho.obj0 != nullptr)
                    PyErr_Format(PyExc_NameError,
                                 "cannot access free variable '%U' where it is not associated "
                                 "with a value in enclosing scope", ho.obj0);
                else
                    PyErr_SetString(PyExc_UnboundLocalError, "unbound cell variable");
                return -1;
            }
            return store_obj(val);
        }

        case HostOpKind::Attr: {
            if (ho.imm0 == ATTR_GET) return store_obj(PyObject_GetAttr(obj(0), ho.obj0));
            if (ho.imm0 == ATTR_SET) return PyObject_SetAttr(obj(0), ho.obj0, obj(1)) < 0 ? -1 : 0;
            if (ho.imm0 == ATTR_DEL)
                return PyObject_SetAttr(obj(0), ho.obj0, nullptr) < 0 ? -1 : 0;
            if (ho.imm0 == ATTR_INLINE_GET) {
                auto* tp = reinterpret_cast<PyTypeObject*>(ho.obj0);
                if (obj(0) != nullptr && Py_TYPE(obj(0)) == tp) {
                    if (PyObject* r = island::load_inline_dict_value(
                            obj(0), tp, static_cast<uint16_t>(ho.imm1))) {
                        return store_obj(r);
                    }
                }
                return ho.obj1 ? store_obj(PyObject_GetAttr(obj(0), ho.obj1)) : -1;
            }
            if (ho.imm0 == ATTR_INLINE_SET) {
                auto* tp = reinterpret_cast<PyTypeObject*>(ho.obj0);
                if (obj(0) != nullptr && Py_TYPE(obj(0)) == tp &&
                    island::store_inline_dict_value(
                        obj(0), tp, static_cast<uint16_t>(ho.imm1), obj(1))) {
                    return 0;
                }
                return PyObject_SetAttr(obj(0), ho.obj1, obj(1)) < 0 ? -1 : 0;
            }
            PyObject* ca[2] = {obj(1), obj(2)};
            PyObject* sup = PyObject_Vectorcall(obj(0), ca, 2, nullptr);
            if (sup == nullptr) return -1;
            PyObject* r = PyObject_GetAttr(sup, ho.obj0);
            Py_DECREF(sup);
            return store_obj(r);
        }

        case HostOpKind::Subscr: {
            if (ho.imm0 == SUBSCR_GET) return store_obj(PyObject_GetItem(obj(0), obj(1)));
            if (ho.imm0 == SUBSCR_SET) {
                const int rc = PyObject_SetItem(obj(0), obj(1), obj(2));
                refresh_safepoint_trip(act);
                return rc < 0 ? -1 : 0;
            }
            if (ho.imm0 == SUBSCR_SET_SCALAR) {
                PyObject* cont = obj(0);
                const int64_t idx = (argc > 1u) ? static_cast<int64_t>(args[1]) : 0;
                prim::val_slot vs{};
                vs.u64 = (argc > 2u) ? args[2] : 0ULL;
                PyObject* val_o = box_slot_value(vs, static_cast<prim::val_rep>(ho.imm1));
                if (val_o == nullptr) return -1;
                if (cont != nullptr && PyList_CheckExact(cont)) {
                    PyObject* old = nullptr;
                    bool list_ok = false;
#ifdef Py_GIL_DISABLED
                    Py_BEGIN_CRITICAL_SECTION(cont);
#endif
                    const Py_ssize_t sz = PyList_GET_SIZE(cont);
                    const Py_ssize_t k = idx < 0 ? static_cast<Py_ssize_t>(idx) + sz
                                                 : static_cast<Py_ssize_t>(idx);
                    if (k >= 0 && k < sz) {
                        old = PyList_GET_ITEM(cont, k);
                        PyList_SET_ITEM(cont, k, val_o);
                        list_ok = true;
                    }
#ifdef Py_GIL_DISABLED
                    Py_END_CRITICAL_SECTION();
#endif
                    if (list_ok) {
                        Py_XDECREF(old);
                        refresh_safepoint_trip(act);
                        return PyErr_Occurred() ? -1 : 0;
                    }
                }
                PyObject* ko = PyLong_FromLongLong(static_cast<long long>(idx));
                const int rc = ko ? PyObject_SetItem(cont, ko, val_o) : -1;
                Py_XDECREF(ko);
                Py_DECREF(val_o);
                refresh_safepoint_trip(act);
                return rc < 0 ? -1 : 0;
            }
            if (ho.imm0 == SUBSCR_DEL) return PyObject_DelItem(obj(0), obj(1)) < 0 ? -1 : 0;
            PyObject* sl = PySlice_New(obj(1), obj(2), nullptr);
            if (sl == nullptr) return -1;
            if (ho.imm0 == SUBSCR_SLICE_GET) {
                PyObject* r = PyObject_GetItem(obj(0), sl);
                Py_DECREF(sl);
                return store_obj(r);
            }
            const int rc = PyObject_SetItem(obj(0), sl, obj(3));
            Py_DECREF(sl);
            return rc < 0 ? -1 : 0;
        }

        case HostOpKind::Number: {
            if (ho.imm0 < NUM_NEG) return store_obj(eval_py_binary(ho.imm0, obj(0), obj(1)));
            if (ho.imm0 == NUM_NEG) return store_obj(PyNumber_Negative(obj(0)));
            if (ho.imm0 == NUM_POS) return store_obj(PyNumber_Positive(obj(0)));
            if (ho.imm0 == NUM_INV) return store_obj(PyNumber_Invert(obj(0)));
            const int t = PyObject_IsTrue(obj(0));
            return (t < 0) ? -1 : store_bool(ho.imm0 == NUM_NOT ? (t == 0) : (t != 0));
        }

        case HostOpKind::Compare: {
            if (ho.imm0 == CMP_IS || ho.imm0 == CMP_IS_NOT)
                return store_bool(ho.imm0 == CMP_IS_NOT ? (obj(0) != obj(1)) : (obj(0) == obj(1)));
            if (ho.imm0 == CMP_IN || ho.imm0 == CMP_NOT_IN) {
                const int c = PySequence_Contains(obj(1), obj(0));
                return (c < 0) ? -1 : store_bool(ho.imm0 == CMP_NOT_IN ? (c == 0) : (c != 0));
            }
            PyObject* r = PyObject_RichCompare(obj(0), obj(1), ho.imm0);
            if (r == nullptr) return -1;
            if (ho.imm1 == 0 && out_rep == prim::val_rep::obj_ref) return store_obj(r);
            const int t = PyObject_IsTrue(r);
            Py_DECREF(r);
            return (t < 0) ? -1 : store_bool(t != 0);
        }

        case HostOpKind::Call: {
            if (ho.imm0 == CL_POS || ho.imm0 == CL_KW) {
                if (argc < 2u) return -1;
                const bool dyn_kw = (ho.imm0 == CL_KW && ho.obj0 == nullptr);
                if (dyn_kw && argc < 3u) return -1;
                PyObject* kwn = (ho.imm0 == CL_KW) ? (dyn_kw ? obj(argc - 1u) : ho.obj0) : nullptr;
                const uint32_t pcnt = argc - (dyn_kw ? 3u : 2u);
                PyObject* sbuf[24]{};
                std::vector<PyObject*> hbuf;
                PyObject** pargs = (pcnt <= 24u) ? sbuf : (hbuf.resize(pcnt), hbuf.data());
                for (uint32_t i = 0; i < pcnt; ++i) pargs[i] = obj(i + 2u);
                PyObject* r = invoke_py_vectorcall(obj(0), obj(1), pargs, pcnt, kwn);
                refresh_safepoint_trip(act);
                return store_obj(r);
            }
            if (argc < 4u) return -1;
            PyObject* fn_ex = obj(0) ? obj(0) : obj(1);
            PyObject* self_ex = obj(0) ? obj(1) : nullptr;
            PyObject* ptup = PySequence_Tuple(obj(2));
            if (ptup == nullptr) return -1;
            if (self_ex != nullptr) {
                const Py_ssize_t pn = PyTuple_GET_SIZE(ptup);
                PyObject* ws = PyTuple_New(pn + 1);
                if (ws == nullptr) return Py_DECREF(ptup), -1;
                PyTuple_SET_ITEM(ws, 0, Py_NewRef(self_ex));
                for (Py_ssize_t i = 0; i < pn; ++i)
                    PyTuple_SET_ITEM(ws, i + 1, Py_NewRef(PyTuple_GET_ITEM(ptup, i)));
                Py_DECREF(ptup);
                ptup = ws;
            }
            PyObject* kw_dict = nullptr;
            if (obj(3) != nullptr) {
                if (PyDict_CheckExact(obj(3))) kw_dict = Py_NewRef(obj(3));
                else {
                    kw_dict = PyDict_New();
                    if (kw_dict == nullptr || merge_kwargs_strict(kw_dict, obj(3)) < 0) {
                        Py_XDECREF(kw_dict);
                        Py_DECREF(ptup);
                        return -1;
                    }
                }
            }
            PyObject* r = PyObject_Call(fn_ex, ptup, kw_dict);
            Py_DECREF(ptup);
            Py_XDECREF(kw_dict);
            return store_obj(r);
        }

        case HostOpKind::Build: {
            if (ho.imm0 == BLD_TUPLE || ho.imm0 == BLD_LIST) {
                PyObject* seq = (ho.imm0 == BLD_TUPLE) ? PyTuple_New(argc) : PyList_New(argc);
                if (!seq) return -1;
                for (uint32_t i = 0; i < argc; ++i) {
                    if (ho.imm0 == BLD_TUPLE) PyTuple_SET_ITEM(seq, i, Py_NewRef(obj(i)));
                    else                      PyList_SET_ITEM(seq, i, Py_NewRef(obj(i)));
                }
                return store_obj(seq);
            }
            if (ho.imm0 == BLD_SET) {
                PyObject* s = PySet_New(nullptr);
                if (!s) return -1;
                for (uint32_t i = 0; i < argc; ++i)
                    if (PySet_Add(s, obj(i)) < 0) return Py_DECREF(s), -1;
                return store_obj(s);
            }
            if (ho.imm0 == BLD_MAP) {
                PyObject* m = PyDict_New();
                if (!m) return -1;
                if (ho.obj0 != nullptr && PyTuple_Check(ho.obj0)) {
                    const auto kn = static_cast<uint32_t>(PyTuple_GET_SIZE(ho.obj0));
                    for (uint32_t i = 0; i < std::min(kn, argc); ++i)
                        if (PyDict_SetItem(m, PyTuple_GET_ITEM(ho.obj0, i), obj(i)) < 0)
                            return Py_DECREF(m), -1;
                } else {
                    for (uint32_t i = 0; i + 1u < argc; i += 2u)
                        if (PyDict_SetItem(m, obj(i), obj(i + 1u)) < 0)
                            return Py_DECREF(m), -1;
                }
                return store_obj(m);
            }
            if (ho.imm0 == BLD_SLICE)
                return store_obj(PySlice_New(obj(0), obj(1), argc >= 3u ? obj(2) : nullptr));
            if (ho.imm0 == BLD_STR) {
                PyObject* sep = PyUnicode_FromStringAndSize("", 0);
                PyObject* lst = PyList_New(argc);
                if (!sep || !lst) return Py_XDECREF(sep), Py_XDECREF(lst), -1;
                for (uint32_t i = 0; i < argc; ++i) PyList_SET_ITEM(lst, i, Py_NewRef(obj(i)));
                PyObject* r = PyUnicode_Join(sep, lst);
                Py_DECREF(sep);
                Py_DECREF(lst);
                return store_obj(r);
            }
            if (ho.imm0 == CONV_STR) return store_obj(PyObject_Str(obj(0)));
            if (ho.imm0 == CONV_REPR) return store_obj(PyObject_Repr(obj(0)));
            if (ho.imm0 == CONV_ASCII) return store_obj(PyObject_ASCII(obj(0)));
            return store_obj(PyObject_Format(obj(0), argc >= 2u ? obj(1) : nullptr));
        }

        case HostOpKind::Mutate: {
            if (ho.imm0 == MUT_LIST_APPEND) return PyList_Append(obj(0), obj(1)) < 0 ? -1 : 0;
            if (ho.imm0 == MUT_LIST_EXTEND || ho.imm0 == MUT_SET_UPDATE) {
                PyObject* it = PyObject_GetIter(obj(1));
                if (!it) return -1;
                while (PyObject* item = PyIter_Next(it)) {
                    const int rc = (ho.imm0 == MUT_LIST_EXTEND) ? PyList_Append(obj(0), item)
                                                                : PySet_Add(obj(0), item);
                    Py_DECREF(item);
                    if (rc < 0) return Py_DECREF(it), -1;
                }
                Py_DECREF(it);
                return PyErr_Occurred() ? -1 : 0;
            }
            if (ho.imm0 == MUT_SET_ADD) return PySet_Add(obj(0), obj(1)) < 0 ? -1 : 0;
            if (ho.imm0 == MUT_MAP_ADD) return PyDict_SetItem(obj(0), obj(1), obj(2)) < 0 ? -1 : 0;
            if (ho.imm0 == MUT_DICT_UPDATE) return PyDict_Merge(obj(0), obj(1), 1) < 0 ? -1 : 0;
            return merge_kwargs_strict(obj(0), obj(1));
        }

        case HostOpKind::Unpack: {
            if (ho.imm0 == UNPACK_INIT) {
                for (PyObject* p : act.scratch_objs) Py_XDECREF(p);
                act.scratch_objs.clear();
                PyObject* seq = PySequence_Fast(obj(0), "cannot unpack non-iterable object");
                if (!seq) return -1;
                const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
                if (n != ho.imm1) {
                    Py_DECREF(seq);
                    PyErr_Format(PyExc_ValueError, "expected %d values to unpack, got %zd",
                                 ho.imm1, n);
                    return -1;
                }
                act.scratch_objs.resize(static_cast<size_t>(n));
                for (Py_ssize_t i = 0; i < n; ++i)
                    act.scratch_objs[static_cast<size_t>(i)] =
                        Py_NewRef(PySequence_Fast_GET_ITEM(seq, i));
                Py_DECREF(seq);
                return 0;
            }
            const auto idx = static_cast<size_t>(ho.imm1);
            if (idx >= act.scratch_objs.size() || act.scratch_objs[idx] == nullptr) return -1;
            return store_obj(std::exchange(act.scratch_objs[idx], nullptr));
        }

        case HostOpKind::Iter: {
            if (ho.imm0 == ITER_GET) return store_obj(PyObject_GetIter(obj(0)));
            if (ho.imm0 == ITER_NEXT) {
                if (obj(0) == nullptr || !PyIter_Check(obj(0))) {
                    PyErr_SetString(PyExc_TypeError, "invalid iterator in resume");
                    return -1;
                }
                Py_XSETREF(act.iter_val, PyIter_Next(obj(0)));
                if (act.iter_val != nullptr) return out_res.u64 = 1ULL, 0;
                return PyErr_Occurred() ? -1 : (out_res.u64 = 0ULL, 0);
            }
            return act.iter_val ? store_obj(std::exchange(act.iter_val, nullptr)) : -1;
        }

        case HostOpKind::Exc: {
            if (ho.imm0 == EXC_FETCH) {
                PyObject* active = act.cur_exc ? std::exchange(act.cur_exc, nullptr)
                                               : PyErr_GetRaisedException();
                if (active == nullptr) {
                    PyErr_SetString(PyExc_SystemError, "exception handler entered without active exception");
                    return -1;
                }
                return store_obj(active);
            }
            if (ho.imm0 == EXC_ZERO_DIV) {
                PyErr_SetString(PyExc_ZeroDivisionError, "integer division or modulo by zero");
                return -1;
            }
            if (ho.imm0 == EXC_SAVE_SLOT) {
                if (ho.imm1 >= 0 && ho.imm1 < 64) act.cold_stk_shadow[ho.imm1] = obj(0);
                return 0;
            }
            if (ho.imm0 == EXC_UNWIND_SLOT) {
                PyObject* s = (ho.imm1 >= 0 && ho.imm1 < 64 && act.cold_stk_shadow[ho.imm1] != nullptr)
                    ? act.cold_stk_shadow[ho.imm1] : Py_None;
                return store_obj(Py_NewRef(s));
            }
            if (ho.imm0 == EXC_PUSH) {
                if (obj(0) == nullptr) {
                    PyErr_SetString(PyExc_SystemError, "PUSH_EXC_INFO without active exception");
                    return -1;
                }
                PyObject* prev = PyErr_GetHandledException();
                if (prev == nullptr) prev = Py_NewRef(Py_None);
                PyErr_SetHandledException(obj(0));
                return store_obj(prev);
            }
            if (ho.imm0 == EXC_POP) {
                PyErr_SetHandledException((obj(0) == nullptr || obj(0) == Py_None) ? nullptr : obj(0));
                return 0;
            }
            if (ho.imm0 == EXC_MATCH) {
                const int m = PyErr_GivenExceptionMatches(obj(0), obj(1));
                return (m < 0) ? -1 : store_bool(m != 0);
            }
            if (ho.imm0 == EXC_RAISE) {
                if (argc == 0 || obj(0) == nullptr) {
                    if (PyObject* h = PyErr_GetHandledException()) PyErr_SetRaisedException(h);
                    else PyErr_SetString(PyExc_RuntimeError, "No active exception to reraise");
                    return -1;
                }
                PyObject* e = PyExceptionClass_Check(obj(0)) ? PyObject_CallNoArgs(obj(0))
                    : (PyExceptionInstance_Check(obj(0)) ? Py_NewRef(obj(0)) : nullptr);
                if (!e) {
                    if (!PyErr_Occurred())
                        PyErr_SetString(PyExc_TypeError,
                                        "exceptions must derive from BaseException");
                    return -1;
                }
                if (argc >= 2u && obj(1) != nullptr && obj(1) != Py_None)
                    PyException_SetCause(e, Py_NewRef(obj(1)));
                PyErr_SetRaisedException(e);
                return -1;
            }
            if (ho.imm0 == EXC_RERAISE) {
                if (obj(0) != nullptr && PyExceptionInstance_Check(obj(0)))
                    PyErr_SetRaisedException(Py_NewRef(obj(0)));
                else if (!PyErr_Occurred())
                    PyErr_SetString(PyExc_RuntimeError, "reraise without active exception");
                return -1;
            }
            if (ho.imm0 == EXC_WITH_START) {
                PyObject* ex = obj(1);
                PyObject* tp = (ex && ex != Py_None)
                    ? reinterpret_cast<PyObject*>(Py_TYPE(ex)) : Py_None;
                PyObject* tb = (ex && PyExceptionInstance_Check(ex))
                    ? PyException_GetTraceback(ex) : nullptr;
                PyObject* ca[3] = {tp, ex ? ex : Py_None, tb ? tb : Py_None};
                PyObject* r = PyObject_Vectorcall(obj(0), ca, 3, nullptr);
                Py_XDECREF(tb);
                return store_obj(r);
            }
            return store_obj(island::lookup_special_method(obj(0), ho.imm0 - EXC_SPECIAL_BASE));
        }

        case HostOpKind::Meta: {
            if (ho.imm0 == META_MAKE_FN)
                return store_obj(PyFunction_New(obj(0), act.fn->func_globals));
            if (ho.imm0 >= META_SET_FN_BASE) {
                const int fl = ho.imm0 - META_SET_FN_BASE;
                if (fl == 1) PyFunction_SetDefaults(obj(0), obj(1));
                else if (fl == 2) PyFunction_SetKwDefaults(obj(0), obj(1));
                else if (fl == 4) PyFunction_SetAnnotations(obj(0), obj(1));
                else if (fl == 8) PyFunction_SetClosure(obj(0), obj(1));
                else if (fl == 16 && PyFunction_Check(obj(0)))
                    Py_XSETREF(reinterpret_cast<PyFunctionObject*>(obj(0))->func_annotate,
                               Py_NewRef(obj(1)));
                if (PyErr_Occurred()) return -1;
                return out_rep == prim::val_rep::obj_ref ? store_obj(Py_NewRef(obj(0))) : 0;
            }
            if (ho.imm0 == META_IMPORT_NAME) {
                const int lv = (obj(0) && PyLong_Check(obj(0)))
                    ? static_cast<int>(PyLong_AsLong(obj(0))) : 0;
                return store_obj(PyImport_ImportModuleLevelObject(
                    ho.obj0, act.fn->func_globals, act.fn->func_globals,
                    obj(1) ? obj(1) : Py_None, lv));
            }
            if (ho.imm0 == META_IMPORT_FROM) {
                if (PyObject* r = PyObject_GetAttr(obj(0), ho.obj0)) return store_obj(r);
                if (PyErr_ExceptionMatches(PyExc_AttributeError))
                    PyErr_Format(PyExc_ImportError, "cannot import name %R from %R",
                                 ho.obj0, obj(0));
                return -1;
            }
            if (ho.imm0 == META_INTRINSIC_1) {
                if (ho.imm1 == 3) {
                    PyObject* v = (obj(0) && PyObject_TypeCheck(
                                      obj(0), reinterpret_cast<PyTypeObject*>(PyExc_StopIteration)))
                        ? PyObject_GetAttrString(obj(0), "value") : Py_NewRef(Py_None);
                    if (v == nullptr) { PyErr_Clear(); v = Py_NewRef(Py_None); }
                    return store_obj(v);
                }
                if (ho.imm1 == 5) return store_obj(PyNumber_Positive(obj(0)));
                if (ho.imm1 == 6) {
                    PyObject* seq = PySequence_Tuple(obj(0));
                    return seq ? store_obj(seq) : -1;
                }
            }
            PyErr_SetString(PyExc_SystemError, "unsupported CALL_INTRINSIC");
            return -1;
        }
    }
    return -1;
}

/// Allocate and populate a virtualized Python instance from unboxed native field slots.
PyObject* materialize_virt_instance(const UnitRuntimeData& ud, uint16_t ctor_id,
                                    const prim::val_slot* field_slots,
                                    size_t field_count) noexcept {
    if (ctor_id >= ud.virt_ctors.size()) {
        PyErr_SetString(PyExc_SystemError, "invalid virtual constructor id");
        return nullptr;
    }
    const auto& vc = ud.virt_ctors[ctor_id];
    const size_t n = std::min<size_t>({field_count, vc.field_reps.size(), 16u});
    PyObject* boxed[16]{};
    for (size_t i = 0; i < n; ++i) {
        boxed[i] = box_slot_value(field_slots[i], vc.field_reps[i]);
        if (boxed[i] == nullptr) {
            for (size_t k = 0; k < i; ++k) Py_DECREF(boxed[k]);
            return nullptr;
        }
    }
    PyObject* inst = island::alloc_inline_instance(vc.tp, vc.field_names.data(), boxed, n);
    for (size_t i = 0; i < n; ++i) Py_DECREF(boxed[i]);
    return inst;
}

/// Unpack a boxed callee return object into 4-status prim_call_out slots.
uint32_t unpack_callee_return(PyObject* ret_obj, const prim::val_rep* ret_reps,
                              uint8_t ret_count, prim::prim_call_out* out) noexcept {
    if (ret_obj == nullptr) return V16_STATUS_EXC;
    if (ret_count == 1u) {
        if (ret_reps[0] == prim::val_rep::obj_ref) {
            out->rets[0].obj_ref = reinterpret_cast<uint64_t>(ret_obj);
            return V16_STATUS_OK;
        }
        prim::val_slot s{};
        if (try_unbox_to_slot(ret_obj, ret_reps[0], s)) {
            Py_DECREF(ret_obj);
            out->rets[0] = s;
            return V16_STATUS_OK;
        }
        out->rets[0].obj_ref = reinterpret_cast<uint64_t>(ret_obj);
        return V16_STATUS_BOXED;
    }
    if (!PyTuple_CheckExact(ret_obj) || PyTuple_GET_SIZE(ret_obj) != ret_count) {
        out->rets[0].obj_ref = reinterpret_cast<uint64_t>(ret_obj);
        return V16_STATUS_BOXED;
    }
    prim::val_slot tmp[4]{};
    for (uint8_t j = 0; j < ret_count; ++j) {
        if (!try_unbox_to_slot(PyTuple_GET_ITEM(ret_obj, j), ret_reps[j], tmp[j])) {
            out->rets[0].obj_ref = reinterpret_cast<uint64_t>(ret_obj);
            return V16_STATUS_BOXED;
        }
    }
    Py_DECREF(ret_obj);
    for (uint8_t j = 0; j < ret_count; ++j) out->rets[j] = tmp[j];
    return V16_STATUS_OK;
}

/// Execute either a C-API host operation or a detached direct-callee fallback call.
uint32_t direct_call_impl(ActiveActivation* act, UnitRuntimeData* ud, uint32_t call_id,
                          const uint64_t* args, uint32_t argc,
                          prim::prim_call_out* out) noexcept {
    const bool is_relay = (call_id & 0x80000000u) != 0u;
    const uint32_t id = call_id & 0x7FFFFFFFu;
    if (is_relay && out->status != V16_STATUS_DETACHED) return out->status;
    if (id >= K_HOST_OP_BASE) {
        const uint32_t hid = id - K_HOST_OP_BASE;
        if (act == nullptr || ud == nullptr || hid >= ud->host_ops.size()) {
            PyErr_SetString(PyExc_SystemError, "invalid host_op id");
            return V16_STATUS_EXC;
        }
        const HostOpDesc& ho = ud->host_ops[hid];
        const prim::val_rep exec_rep = (ho.catch_mode == 2u) ? prim::val_rep::void_
            : ((ho.catch_mode == 3u) ? prim::val_rep::bool_ : ho.out_rep);
        const int rc = exec_py_capi(*act, ho, args, argc, exec_rep, out->rets[0]);
        if (ho.catch_mode == 0u) return rc < 0 ? V16_STATUS_EXC : V16_STATUS_OK;
        if (rc < 0) {
            if (!(ho.kind == HostOpKind::Exc && ho.imm0 == host_sub::EXC_RERAISE))
                (void)island::attach_frame_traceback(act->fn, static_cast<int>(ho.bc_off), nullptr, 0);
            Py_XSETREF(act->cur_exc, PyErr_GetRaisedException());
            if (ho.catch_mode == 3u) out->rets[0].i64 = -1;
            else                     out->rets[0].u64 = 0ULL;
            return V16_STATUS_OK;
        }
        if (ho.catch_mode == 2u)      out->rets[0].u64 = 1ULL;
        else if (ho.catch_mode == 3u) out->rets[0].i64 = (out->rets[0].u64 != 0ULL) ? 1 : 0;
        return V16_STATUS_OK;
    }
    if (ud == nullptr || id >= ud->callee_slots.size()) {
        PyErr_SetString(PyExc_SystemError, "invalid direct_callee slot");
        return V16_STATUS_EXC;
    }
    const DirectCalleeSlot& sl = ud->callee_slots[id];
    PyObject* boxed_args[16]{};
    const uint8_t n = std::min<uint8_t>({sl.arity, static_cast<uint8_t>(argc), 15u});
    for (uint8_t i = 0; i < n; ++i) {
        prim::val_slot vs{};
        vs.u64 = args[i];
        boxed_args[i] = (sl.arg_reps[i] == prim::val_rep::obj_ref)
            ? Py_XNewRef(reinterpret_cast<PyObject*>(vs.obj_ref))
            : box_slot_value(vs, sl.arg_reps[i]);
        if (boxed_args[i] == nullptr) {
            for (uint8_t k = 0; k < i; ++k) Py_DECREF(boxed_args[k]);
            return V16_STATUS_EXC;
        }
    }
    PyObject* ret = PyObject_Vectorcall(reinterpret_cast<PyObject*>(sl.callee_fn),
                                        boxed_args, n, nullptr);
    for (uint8_t i = 0; i < n; ++i) Py_DECREF(boxed_args[i]);
    if (act != nullptr) refresh_safepoint_trip(*act);
    return unpack_callee_return(ret, sl.ret_reps, sl.ret_count, out);
}

struct ResumeBridgeCtx {
    ActiveActivation*      act       = nullptr;
    UnitRuntimeData*       ud        = nullptr;
    prim::step_cursor*     cur_ptr   = nullptr;
    uint32_t               cp_id     = 0;
    PyFrameObject*         obs_frame = nullptr;
    uint64_t               vhandles[64]{};
    std::vector<PyObject*> temp_refs;
    uint64_t               steps     = 0;

    ~ResumeBridgeCtx() noexcept {
        Py_XDECREF(obs_frame);
        for (PyObject* o : temp_refs) Py_XDECREF(o);
    }
};

/// Resolve step_cursor slot pointer and bound flag for local/temp index idx.
prim::val_slot* cursor_local_ptr(prim::step_cursor& cur, uint16_t idx, bool& bound) noexcept {
    if (idx < V16_HOT_SLOTS) {
        bound = ((cur.assigned_mask_lo >> idx) & 1u) != 0u;
        return &cur.slots[idx];
    }
    const uint32_t eidx = idx - V16_HOT_SLOTS;
    if (cur.ext_locals == nullptr || eidx >= cur.ext_locals_count) return bound = false, nullptr;
    bound = (cur.ext_assigned != nullptr) ? (cur.ext_assigned[eidx] != 0u) : true;
    return &cur.ext_locals[eidx];
}

/// Update step_cursor bound flag for local/temp index idx.
void set_cursor_local_bound(prim::step_cursor& cur, uint16_t idx, bool bound) noexcept {
    if (idx < V16_HOT_SLOTS) {
        const uint32_t bit = 1u << idx;
        cur.assigned_mask_lo = bound ? (cur.assigned_mask_lo | bit)
                                     : (cur.assigned_mask_lo & ~bit);
    } else if (const uint32_t eidx = idx - V16_HOT_SLOTS;
               cur.ext_assigned != nullptr && eidx < cur.ext_locals_count) {
        cur.ext_assigned[eidx] = bound ? 1u : 0u;
    }
}

/// Handle named-local load/store/delete events inside prim::resume_boxed.
int host_on_local_event(void* raw_ctx, const prim::local_event& ev, prim::val_slot* ssa_vals,
                        prim::step_cursor* cur) noexcept {
    auto* rctx = static_cast<ResumeBridgeCtx*>(raw_ctx);
    bool is_bound = false;
    prim::val_slot* slot = cursor_local_ptr(*cur, ev.slot_idx, is_bound);
    if (slot == nullptr) return -1;
    if ((!is_bound || slot->obj_ref == 0ULL) &&
        (ev.op == prim::local_op::load || ev.op == prim::local_op::load_and_clear) &&
        rctx->cp_id < rctx->ud->cp_virt_locals.size()) {
        for (const auto& [ls, vid] : rctx->ud->cp_virt_locals[rctx->cp_id]) {
            if (ls == ev.slot_idx && vid < 64u && rctx->vhandles[vid] != 0ULL) {
                slot->obj_ref = rctx->vhandles[vid];
                set_cursor_local_bound(*cur, ev.slot_idx, true);
                is_bound = true;
                break;
            }
        }
    }
    if (ev.op == prim::local_op::load) {
        if (!is_bound || slot->obj_ref == 0ULL) {
            PyErr_SetString(PyExc_UnboundLocalError,
                            "cannot access local variable before assignment");
            return -1;
        }
        return ssa_vals[ev.ssa_val_id] = *slot, 0;
    }
    if (ev.op == prim::local_op::load_and_clear) {
        ssa_vals[ev.ssa_val_id].obj_ref = is_bound ? slot->obj_ref : 0ULL;
        slot->obj_ref = 0ULL;
        set_cursor_local_bound(*cur, ev.slot_idx, false);
        return 0;
    }
    if (ev.op == prim::local_op::store) {
        auto* nv = reinterpret_cast<PyObject*>(ssa_vals[ev.ssa_val_id].obj_ref);
        if (nv != nullptr) {
            Py_INCREF(nv);
            rctx->temp_refs.push_back(nv);
        }
        slot->obj_ref = reinterpret_cast<uint64_t>(nv);
        set_cursor_local_bound(*cur, ev.slot_idx, nv != nullptr);
        return 0;
    }
    if (ev.op == prim::local_op::del) {
        if (!is_bound || slot->obj_ref == 0ULL) {
            PyErr_SetString(PyExc_UnboundLocalError,
                            "cannot delete local variable before assignment");
            return -1;
        }
        slot->obj_ref = 0ULL;
        set_cursor_local_bound(*cur, ev.slot_idx, false);
    }
    return 0;
}

/// Materialize a virtual object on cutpoint entry into prim::resume_boxed from pre-boxed fields.
int host_on_materialize_virt(void* raw_ctx, const prim::virt_obj_plan& plan,
                             const prim::val_slot* fields, uint64_t* out_obj) noexcept {
    auto* rctx = static_cast<ResumeBridgeCtx*>(raw_ctx);
    if (plan.ctor_desc_id >= rctx->ud->virt_ctors.size()) return -1;
    const auto& vc = rctx->ud->virt_ctors[plan.ctor_desc_id];
    const size_t n = std::min<size_t>({plan.field_count, vc.field_names.size(), 16u});
    PyObject* boxed[16]{};
    for (size_t i = 0; i < n; ++i) {
        boxed[i] = fields ? reinterpret_cast<PyObject*>(fields[i].obj_ref) : nullptr;
        if (boxed[i] == nullptr) return -1;
    }
    PyObject* inst = island::alloc_inline_instance(vc.tp, vc.field_names.data(), boxed, n);
    if (inst == nullptr) return -1;
    rctx->temp_refs.push_back(inst);
    *out_obj = reinterpret_cast<uint64_t>(inst);
    return 0;
}

void host_on_release_span(void*, uint8_t stream_slot, prim::step_cursor*) noexcept {
    span_release_helper(stream_slot, nullptr);
}
int host_on_lock_cs(void*, uint16_t cs_slot, uint64_t lhs_obj, uint64_t rhs_obj,
                    prim::step_cursor*) noexcept {
    return cs_enter_helper(lhs_obj, rhs_obj, cs_slot), 0;
}
int host_on_unlock_cs(void*, uint16_t cs_slot, prim::step_cursor*) noexcept {
    return cs_exit_helper(cs_slot), 0;
}

/// Execute box, unbox, and call_direct nodes inside prim::resume_boxed.
int host_on_prim(void* raw_ctx, uint32_t node_id, const prim::prim_node& n,
                 std::span<const uint32_t> extra_args, prim::val_slot* ssa_vals,
                 prim::step_cursor*) noexcept {
    auto* rctx = static_cast<ResumeBridgeCtx*>(raw_ctx);
    rctx->steps += 1u;
    const auto op = static_cast<prim::prim_op>(n.op);
    if (op == prim::prim_op::box) {
        PyObject* b = box_slot_value(ssa_vals[n.lhs], static_cast<prim::val_rep>(n.policy));
        if (b == nullptr) return -1;
        rctx->temp_refs.push_back(b);
        return ssa_vals[node_id].obj_ref = reinterpret_cast<uint64_t>(b), 0;
    }
    if (op == prim::prim_op::unbox) {
        if (!try_unbox_to_slot(reinterpret_cast<PyObject*>(ssa_vals[n.lhs].obj_ref),
                               n.rep, ssa_vals[node_id])) {
            PyErr_SetString(PyExc_TypeError, "unbox failed in resume_boxed");
            return -1;
        }
        return 0;
    }
    if (op == prim::prim_op::call_direct) {
        uint64_t raw_args[32]{};
        std::vector<uint64_t> heap_args;
        uint64_t* ap = (extra_args.size() <= 32u)
            ? raw_args : (heap_args.resize(extra_args.size()), heap_args.data());
        for (size_t i = 0; i < extra_args.size(); ++i) ap[i] = ssa_vals[extra_args[i]].u64;
        prim::prim_call_out call_out{};
        const uint32_t st = direct_call_impl(
            rctx->act, rctx->ud, n.lhs, ap, static_cast<uint32_t>(extra_args.size()), &call_out);
        if (st == V16_STATUS_EXC) return -1;
        if (n.rep == prim::val_rep::obj_ref && call_out.rets[0].obj_ref != 0ULL) {
            rctx->temp_refs.push_back(reinterpret_cast<PyObject*>(call_out.rets[0].obj_ref));
        } else if (st == V16_STATUS_BOXED && call_out.rets[0].obj_ref != 0ULL) {
            auto* ro = reinterpret_cast<PyObject*>(call_out.rets[0].obj_ref);
            const bool ok = try_unbox_to_slot(ro, n.rep, call_out.rets[0]);
            Py_DECREF(ro);
            if (!ok) {
                PyErr_SetString(PyExc_TypeError, "unexpected return type in resume_boxed");
                return -1;
            }
        }
        return ssa_vals[node_id] = call_out.rets[0], 0;
    }
    PyErr_SetString(PyExc_SystemError, "unexpected prim_op in cold resume_boxed");
    return -1;
}

/// Box final return values at PRIM_RETURN_BB exit from prim::resume_boxed.
int host_on_return(void*, std::span<const prim::val_slot> ret_vals,
                   std::span<const prim::val_rep> ret_reps, uint64_t* out_obj) noexcept {
    if (ret_vals.empty()) return *out_obj = reinterpret_cast<uint64_t>(Py_NewRef(Py_None)), 0;
    if (ret_vals.size() == 1u) {
        PyObject* r = (ret_reps[0] == prim::val_rep::obj_ref)
            ? Py_XNewRef(reinterpret_cast<PyObject*>(ret_vals[0].obj_ref))
            : box_slot_value(ret_vals[0], ret_reps[0]);
        return r ? (*out_obj = reinterpret_cast<uint64_t>(r), 0) : -1;
    }
    PyObject* tup = PyTuple_New(static_cast<Py_ssize_t>(ret_vals.size()));
    if (tup == nullptr) return -1;
    for (size_t i = 0; i < ret_vals.size(); ++i) {
        PyObject* it = (ret_reps[i] == prim::val_rep::obj_ref)
            ? Py_XNewRef(reinterpret_cast<PyObject*>(ret_vals[i].obj_ref))
            : box_slot_value(ret_vals[i], ret_reps[i]);
        if (it == nullptr) return Py_DECREF(tup), -1;
        PyTuple_SET_ITEM(tup, static_cast<Py_ssize_t>(i), it);
    }
    return *out_obj = reinterpret_cast<uint64_t>(tup), 0;
}

/// Attach a synthetic CPython traceback frame with live locals on unhandled exception exit.
int host_on_unhandled_exc(void* raw_ctx, uint32_t bc_offset) noexcept {
    auto* rctx = static_cast<ResumeBridgeCtx*>(raw_ctx);
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unhandled exception in resume");
    auto* co = reinterpret_cast<PyCodeObject*>(rctx->act->fn->func_code);
    const auto nplus = static_cast<size_t>(co->co_nlocalsplus);
    std::vector<PyObject*> locs(nplus, nullptr);
    if (rctx->cur_ptr != nullptr) {
        for (size_t i = 0; i < nplus; ++i) {
            bool bnd = false;
            prim::val_slot* sp = cursor_local_ptr(*rctx->cur_ptr, static_cast<uint16_t>(i), bnd);
            if (bnd && sp != nullptr && sp->obj_ref != 0ULL)
                locs[i] = reinterpret_cast<PyObject*>(sp->obj_ref);
        }
    }
    (void)island::attach_frame_traceback(rctx->act->fn, static_cast<int>(bc_offset),
                                         locs.data(), nplus);
    return -1;
}

/// Dispatch PEP 669 LINE callbacks and sys.settrace line events with synchronized frame locals.
prim::step_verdict obs_on_line_step(void* raw_ctx, uint32_t, uint8_t, prim::prim_loc loc,
                                    const prim::step_cursor* cur) noexcept {
    if (loc.py_lineno <= 0) return V16_STEP_CONTINUE;
    auto* rctx = static_cast<ResumeBridgeCtx*>(raw_ctx);
    PyThreadState* ts = PyThreadState_GetUnchecked();
    auto* co = reinterpret_cast<PyCodeObject*>(rctx->act->fn->func_code);

    PyObject* cbs[8]{};
    const size_t n_cbs = island::collect_line_callbacks(ts, co, cbs, 8u);
    for (size_t i = 0; i < n_cbs; ++i) {
        PyObject* ln_o = PyLong_FromLong(loc.py_lineno);
        if (ln_o == nullptr) {
            for (size_t k = i; k < n_cbs; ++k) Py_DECREF(cbs[k]);
            return V16_STEP_ABORT;
        }
        PyObject* ma[2] = {reinterpret_cast<PyObject*>(co), ln_o};
        PyObject* mr = PyObject_Vectorcall(cbs[i], ma, 2, nullptr);
        Py_DECREF(ln_o);
        Py_DECREF(cbs[i]);
        if (mr == nullptr) {
            for (size_t k = i + 1u; k < n_cbs; ++k) Py_DECREF(cbs[k]);
            return V16_STEP_ABORT;
        }
        Py_DECREF(mr);
    }
    if (ts != nullptr && ts->c_tracefunc != nullptr) {
        if (rctx->obs_frame == nullptr) {
            rctx->obs_frame = PyFrame_New(ts, co, rctx->act->fn->func_globals, nullptr);
            if (rctx->obs_frame == nullptr) PyErr_Clear();
        }
        if (rctx->obs_frame != nullptr && cur != nullptr) {
            const auto nplus = static_cast<size_t>(co->co_nlocalsplus);
            std::vector<PyObject*> loc_objs(nplus, nullptr);
            auto& mcur = const_cast<prim::step_cursor&>(*cur);
            for (size_t i = 0; i < nplus; ++i) {
                bool bnd = false;
                prim::val_slot* sp = cursor_local_ptr(mcur, static_cast<uint16_t>(i), bnd);
                if (bnd && sp != nullptr && sp->obj_ref != 0ULL)
                    loc_objs[i] = reinterpret_cast<PyObject*>(sp->obj_ref);
            }
            island::sync_frame_locals(rctx->obs_frame, rctx->act->fn, loc_objs.data(), nplus);
            island::sync_frame_offset(rctx->obs_frame, co, static_cast<int>(loc.bc_offset));
            if (ts->c_tracefunc(ts->c_traceobj, rctx->obs_frame, PyTrace_LINE, Py_None) != 0)
                return V16_STEP_ABORT;
        }
    }
    return V16_STEP_CONTINUE;
}

} // namespace

ActiveActivation::ActiveActivation(UnitRuntimeData* u, PyFunctionObject* f) noexcept
    : prev(tl_top_act), ud(u), fn(f) {
    tl_top_act = this;
}

ActiveActivation::~ActiveActivation() noexcept {
    PyObject* exc = PyErr_GetRaisedException();
#ifdef Py_GIL_DISABLED
    for (int s = 15; s >= 0; --s) {
        if (cs_arity[s] == 2u) PyCriticalSection2_End(&cs2[s]);
        else if (cs_arity[s] == 1u) PyCriticalSection_End(&cs1[s]);
        cs_arity[s] = 0u;
    }
#endif
    for (int s = V16_MAX_STREAMS - 1; s >= 0; --s) {
        if (span_held[s]) {
            PyBuffer_Release(&bufs[s]);
            span_held[s] = false;
        }
    }
    Py_XDECREF(iter_val);
    Py_XDECREF(cur_exc);
    Py_XDECREF(deopt_result);
    for (PyObject* o : exc_stack) Py_XDECREF(o);
    for (PyObject* o : scratch_objs) Py_XDECREF(o);
    if (exc != nullptr) PyErr_SetRaisedException(exc);
    tl_top_act = prev;
}

ActiveActivation* current_activation() noexcept { return tl_top_act; }

PyObject* box_slot_value(prim::val_slot s, prim::val_rep rep) noexcept {
    switch (rep) {
        case prim::val_rep::bool_:   return PyBool_FromLong((s.u64 & 1ULL) != 0ULL ? 1 : 0);
        case prim::val_rep::i8:      return PyLong_FromLong(static_cast<int8_t>(s.i64));
        case prim::val_rep::u8:      return PyLong_FromUnsignedLong(static_cast<uint8_t>(s.u64));
        case prim::val_rep::i16:     return PyLong_FromLong(static_cast<int16_t>(s.i64));
        case prim::val_rep::u16:     return PyLong_FromUnsignedLong(static_cast<uint16_t>(s.u64));
        case prim::val_rep::i32:     return PyLong_FromLong(static_cast<int32_t>(s.i64));
        case prim::val_rep::u32:     return PyLong_FromUnsignedLong(static_cast<uint32_t>(s.u64));
        case prim::val_rep::i64:     return PyLong_FromLongLong(static_cast<long long>(s.i64));
        case prim::val_rep::u64:
            return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(s.u64));
        case prim::val_rep::f32: {
            float f = 0.0f;
            std::memcpy(&f, &s.u64, sizeof(float));
            return PyFloat_FromDouble(static_cast<double>(f));
        }
        case prim::val_rep::f64:     return PyFloat_FromDouble(s.f64);
        case prim::val_rep::obj_ref: return Py_XNewRef(reinterpret_cast<PyObject*>(s.obj_ref));
        default:                     return Py_NewRef(Py_None);
    }
}

bool try_unbox_to_slot(PyObject* obj, prim::val_rep rep, prim::val_slot& out,
                       bool pep484_float) noexcept {
    if (obj == nullptr) return false;
    if (rep == prim::val_rep::obj_ref)
        return out.obj_ref = reinterpret_cast<uint64_t>(obj), true;
    if (rep == prim::val_rep::bool_)
        return PyBool_Check(obj) && (out.u64 = (obj == Py_True) ? 1ULL : 0ULL, true);
    if (rep == prim::val_rep::f64) {
        if (PyFloat_CheckExact(obj)) return out.f64 = PyFloat_AS_DOUBLE(obj), true;
        if (pep484_float && PyLong_CheckExact(obj) && !PyBool_Check(obj)) {
            const double d = PyLong_AsDouble(obj);
            if (!(d == -1.0 && PyErr_Occurred())) return out.f64 = d, true;
            PyErr_Clear();
        }
        return false;
    }
    if (rep == prim::val_rep::f32) {
        if (!PyFloat_CheckExact(obj)) return false;
        const float f = static_cast<float>(PyFloat_AS_DOUBLE(obj));
        out.u64 = 0ULL;
        std::memcpy(&out.u64, &f, sizeof(float));
        return true;
    }
    if (rep == prim::val_rep::u64) {
        if (!PyLong_CheckExact(obj) || PyBool_Check(obj)) return false;
        const unsigned long long uv = PyLong_AsUnsignedLongLong(obj);
        if (uv == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        return out.u64 = static_cast<uint64_t>(uv), true;
    }
    if (!PyLong_CheckExact(obj) || PyBool_Check(obj)) return false;
    int ovf = 0;
    const long long iv = PyLong_AsLongLongAndOverflow(obj, &ovf);
    if (ovf != 0 || (iv == -1 && PyErr_Occurred())) return PyErr_Clear(), false;
    out.i64 = static_cast<int64_t>(iv);
    return true;
}

uint64_t box_i64_helper(int64_t v) noexcept {
    return reinterpret_cast<uint64_t>(PyLong_FromLongLong(static_cast<long long>(v)));
}

uint64_t box_f64_helper(double v) noexcept {
    return reinterpret_cast<uint64_t>(PyFloat_FromDouble(v));
}

int64_t unbox_i64_helper(uint64_t raw, int32_t* ok_out) noexcept {
    prim::val_slot s{};
    const bool ok = try_unbox_to_slot(reinterpret_cast<PyObject*>(raw), prim::val_rep::i64, s);
    if (ok_out != nullptr) *ok_out = ok ? 1 : 0;
    return ok ? s.i64 : 0;
}

double unbox_f64_helper(uint64_t raw, int32_t* ok_out) noexcept {
    auto* obj = reinterpret_cast<PyObject*>(raw);
    if (obj != nullptr) {
        if (PyFloat_CheckExact(obj)) {
            if (ok_out != nullptr) *ok_out = 1;
            return PyFloat_AS_DOUBLE(obj);
        }
        if (PyLong_CheckExact(obj) && !PyBool_Check(obj)) {
            const double d = PyLong_AsDouble(obj);
            if (!(d == -1.0 && PyErr_Occurred())) {
                if (ok_out != nullptr) *ok_out = 1;
                return d;
            }
            PyErr_Clear();
        }
    }
    if (ok_out != nullptr) *ok_out = 0;
    return 0.0;
}

int32_t span_acquire_helper(uint64_t raw_obj, uint32_t slot, uint32_t policy, void*) noexcept {
    ActiveActivation* act = tl_top_act;
    auto* obj = reinterpret_cast<PyObject*>(raw_obj);
    if (act == nullptr || obj == nullptr || slot >= V16_MAX_STREAMS) return -1;
    if (act->span_held[slot]) {
        PyBuffer_Release(&act->bufs[slot]);
        act->span_held[slot] = false;
    }
    const bool need_write = (policy & K_SPAN_POL_WRITABLE) != 0u;
    const uint8_t want_rep = static_cast<uint8_t>(policy & K_SPAN_REP_MASK);
    const int flags = PyBUF_FORMAT | PyBUF_STRIDES | (need_write ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, &act->bufs[slot], flags) != 0) return PyErr_Clear(), -1;
    Py_buffer& bf = act->bufs[slot];
    const uint8_t got_rep = parse_pep3118_format(bf.format, bf.itemsize);
    if (bf.ndim != 1 || bf.itemsize <= 0 || (want_rep != 0u && got_rep != want_rep)) {
        PyBuffer_Release(&bf);
        return -1;
    }
    const Py_ssize_t len = (bf.shape != nullptr) ? bf.shape[0] : (bf.len / bf.itemsize);
    const Py_ssize_t st  = (bf.strides != nullptr) ? bf.strides[0] : bf.itemsize;
    act->views[slot] = prim::stream_view{
        .ro_base      = static_cast<const uint8_t*>(bf.buf),
        .rw_base      = (need_write && bf.readonly == 0) ? static_cast<uint8_t*>(bf.buf) : nullptr,
        .stride       = static_cast<ptrdiff_t>(st),
        .elem_count   = len > 0 ? static_cast<size_t>(len) : 0u,
        .elem_kind    = got_rep,
        .elem_size    = static_cast<uint8_t>(bf.itemsize),
        .stream_flags = static_cast<uint8_t>(need_write ? 1u : 0u),
        .reserved_u8  = 0u,
        .reserved_u32 = 0u,
    };
    act->span_held[slot] = true;
    return 0;
}

void span_release_helper(uint32_t slot, void*) noexcept {
    ActiveActivation* act = tl_top_act;
    if (act == nullptr || slot >= V16_MAX_STREAMS || !act->span_held[slot]) return;
    PyBuffer_Release(&act->bufs[slot]);
    act->span_held[slot] = false;
    act->views[slot]     = prim::stream_view{};
}

uint64_t span_view_base_leaf(uint64_t slot, int64_t req_len, uint64_t classify_count) noexcept {
    ActiveActivation* act = tl_top_act;
    if (act == nullptr || slot >= V16_MAX_STREAMS || !act->span_held[slot]) return 0ULL;
    const auto& vw = act->views[slot];
    if (req_len > 0 && vw.elem_count < static_cast<size_t>(req_len)) return 0ULL;
    if (classify_count > 0u && classify_count <= V16_MAX_STREAMS) {
        record_strip_exec_mode(
            substrate::classify_stream_views({act->views, static_cast<size_t>(classify_count)}));
    }
    const void* ptr = vw.rw_base != nullptr ? static_cast<const void*>(vw.rw_base)
                                            : static_cast<const void*>(vw.ro_base);
    if (ptr == nullptr && req_len <= 0) return 1ULL;
    return reinterpret_cast<uint64_t>(ptr);
}

int64_t span_view_stride_leaf(uint64_t slot) noexcept {
    ActiveActivation* act = tl_top_act;
    if (act == nullptr || slot >= V16_MAX_STREAMS || !act->span_held[slot]) return 0;
    return static_cast<int64_t>(act->views[slot].stride);
}

void cs_enter_helper(uint64_t lhs_obj, uint64_t rhs_obj, uint32_t slot) noexcept {
#ifdef Py_GIL_DISABLED
    ActiveActivation* act = tl_top_act;
    if (act == nullptr || slot >= 16u || lhs_obj == 0ULL) return;
    auto* a = reinterpret_cast<PyObject*>(lhs_obj);
    auto* b = reinterpret_cast<PyObject*>(rhs_obj);
    if (b != nullptr && b != a) {
        PyCriticalSection2_Begin(&act->cs2[slot], a, b);
        act->cs_arity[slot] = 2u;
    } else {
        PyCriticalSection_Begin(&act->cs1[slot], a);
        act->cs_arity[slot] = 1u;
    }
#else
    (void)lhs_obj; (void)rhs_obj; (void)slot;
#endif
}

void cs_exit_helper(uint32_t slot) noexcept {
#ifdef Py_GIL_DISABLED
    ActiveActivation* act = tl_top_act;
    if (act == nullptr || slot >= 16u || act->cs_arity[slot] == 0u) return;
    if (act->cs_arity[slot] == 2u) PyCriticalSection2_End(&act->cs2[slot]);
    else                           PyCriticalSection_End(&act->cs1[slot]);
    act->cs_arity[slot] = 0u;
#else
    (void)slot;
#endif
}

int64_t commit_virt_helper(uint32_t tag, const uint64_t* args,
                           uint32_t argc, int32_t* err_out) noexcept {
    ActiveActivation* act = tl_top_act;
    if (err_out != nullptr) *err_out = 0;
    if (act == nullptr || act->ud == nullptr || tag >= act->ud->virt_ctors.size()) {
        if (err_out != nullptr) *err_out = 1;
        return 0;
    }
    prim::val_slot fslots[16]{};
    const size_t n = std::min<size_t>(argc, 16u);
    for (size_t i = 0; i < n; ++i) fslots[i].u64 = args[i];
    PyObject* inst = materialize_virt_instance(*act->ud, static_cast<uint16_t>(tag), fslots, n);
    if (inst == nullptr && err_out != nullptr) *err_out = 1;
    return static_cast<int64_t>(reinterpret_cast<uintptr_t>(inst));
}

uint32_t direct_call_helper(uint32_t call_id, const uint64_t* args, uint32_t argc,
                            prim::prim_call_out* out, void* ctx) noexcept {
    return direct_call_impl(tl_top_act, static_cast<UnitRuntimeData*>(ctx),
                            call_id, args, argc, out);
}

int32_t on_deopt_spill_helper(uint32_t cp_id, uint32_t fault_kind,
                              const prim::val_slot* live_slots,
                              uint32_t slot_count, void* ctx) noexcept {
    ActiveActivation* act = tl_top_act;
    auto* ud = static_cast<UnitRuntimeData*>(ctx);
    if (act == nullptr || ud == nullptr || ud->resume_g == nullptr) return -1;
    act->deopt_handled = true;
    FnMeta* meta = ud->owner_meta;

    if (cp_id == 0xFFFFu || cp_id >= ud->resume_g->cutpoints.size()) {
        record_deopt_event(0u, meta);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_MemoryError, "native allocation failed");
        auto* co = reinterpret_cast<PyCodeObject*>(act->fn->func_code);
        const auto nplus = static_cast<size_t>(co->co_nlocalsplus);
        std::vector<PyObject*> locs(nplus, nullptr);
        for (size_t i = 0; i < std::min<size_t>(ud->arg_count, nplus); ++i)
            locs[i] = act->entry_args[i];
        (void)island::attach_frame_traceback(act->fn, 0, locs.data(), nplus);
        return -1;
    }

    PyObject* saved_exc = PyErr_GetRaisedException();
    const uint16_t total_locals = ud->resume_g->local_count;
    const auto& entry_cp = ud->resume_g->cutpoints[cp_id];
    prim::step_cursor cur{};
    const uint32_t eff_fault =
        (fault_kind == V16_FAULT_CALLEE_EXC && saved_exc == nullptr) ? V16_FAULT_NONE : fault_kind;
    cur.active_cutpoint_id = static_cast<uint16_t>(cp_id);
    cur.fault_kind         = static_cast<uint16_t>(eff_fault);
    cur.active_cs_mask     = static_cast<uint16_t>(entry_cp.active_cs_mask);
    cur.active_span_mask   = static_cast<uint16_t>(entry_cp.active_span_mask);

    const uint32_t need_slots = std::max<uint32_t>(slot_count, uint32_t{total_locals} + 32u);
    std::vector<prim::val_slot> ext_locs;
    std::vector<uint8_t> ext_bnd;
    if (need_slots > V16_HOT_SLOTS) {
        const uint32_t ext_n = need_slots - V16_HOT_SLOTS;
        ext_locs.assign(ext_n, prim::val_slot{});
        ext_bnd.assign(ext_n, 0u);
        cur.ext_locals       = ext_locs.data();
        cur.ext_assigned     = ext_bnd.data();
        cur.ext_locals_count = ext_n;
    }

    ResumeBridgeCtx rctx{};
    rctx.act     = act;
    rctx.ud      = ud;
    rctx.cur_ptr = &cur;
    rctx.cp_id   = cp_id;

    const std::vector<prim::val_rep> empty_reps;
    const auto& reps = (cp_id < ud->cp_slot_reps.size()) ? ud->cp_slot_reps[cp_id] : empty_reps;
    const std::vector<uint16_t> empty_owned;
    const auto& owned_sl =
        (cp_id < ud->cp_owned_slots.size()) ? ud->cp_owned_slots[cp_id] : empty_owned;
    bool box_failed = false;
    for (uint32_t s = 0; s < slot_count && !box_failed; ++s) {
        const prim::val_rep r = (s < reps.size()) ? reps[s] : prim::val_rep::void_;
        if (r == prim::val_rep::void_) continue;
        bool dummy = false;
        prim::val_slot* dst = cursor_local_ptr(cur, static_cast<uint16_t>(s), dummy);
        if (dst == nullptr) continue;
        if (r == prim::val_rep::obj_ref) {
            auto* o = reinterpret_cast<PyObject*>(live_slots[s].obj_ref);
            if (s < total_locals) {
                if (o == nullptr) continue;
                const bool is_owned = std::find(owned_sl.begin(), owned_sl.end(),
                                                static_cast<uint16_t>(s)) != owned_sl.end();
                if (!is_owned) {
                    Py_INCREF(o);
                    rctx.temp_refs.push_back(o);
                }
            }
            dst->obj_ref = reinterpret_cast<uint64_t>(o);
            set_cursor_local_bound(cur, static_cast<uint16_t>(s), true);
        } else {
            PyObject* b = box_slot_value(live_slots[s], r);
            if (b == nullptr) { box_failed = true; break; }
            rctx.temp_refs.push_back(b);
            dst->obj_ref = reinterpret_cast<uint64_t>(b);
            set_cursor_local_bound(cur, static_cast<uint16_t>(s), true);
        }
        if (s >= total_locals && (s - total_locals) < 64u)
            act->cold_stk_shadow[s - total_locals] = reinterpret_cast<PyObject*>(dst->obj_ref);
    }

    if (!box_failed && cp_id < ud->cp_range_info.size() &&
        ud->cp_range_info[cp_id].cur_slot != UINT16_MAX) {
        const auto& ri = ud->cp_range_info[cp_id];
        if (ri.cur_slot < slot_count && ri.stop_slot < slot_count && ri.step_slot < slot_count) {
            const int64_t stp = live_slots[ri.step_slot].i64;
            const int64_t nxt = live_slots[ri.cur_slot].i64 + (ri.advance ? stp : 0);
            PyObject* ro = PyObject_CallFunction(
                reinterpret_cast<PyObject*>(&PyRange_Type), "LLL",
                static_cast<long long>(nxt),
                static_cast<long long>(live_slots[ri.stop_slot].i64),
                static_cast<long long>(stp));
            PyObject* it = ro ? PyObject_GetIter(ro) : nullptr;
            Py_XDECREF(ro);
            if (it == nullptr) {
                box_failed = true;
            } else {
                rctx.temp_refs.push_back(it);
                bool dmy = false;
                if (prim::val_slot* sp0 = cursor_local_ptr(cur, ri.stack_slot, dmy)) {
                    sp0->obj_ref = reinterpret_cast<uint64_t>(it);
                    set_cursor_local_bound(cur, ri.stack_slot, true);
                }
            }
        }
    }
    if (cp_id < ud->cp_owned_slots.size()) {
        for (uint16_t os : ud->cp_owned_slots[cp_id]) {
            if (os < slot_count && live_slots[os].obj_ref != 0ULL)
                rctx.temp_refs.push_back(reinterpret_cast<PyObject*>(live_slots[os].obj_ref));
        }
    }

    if (saved_exc != nullptr) PyErr_SetRaisedException(saved_exc);
    if (box_failed) {
        record_deopt_event(0u, meta);
        (void)host_on_unhandled_exc(&rctx, entry_cp.bc_offset);
        return -1;
    }

    if (meta != nullptr && !meta->destroyed.load(std::memory_order_acquire)) {
        const uint32_t d = meta->total_deopts.fetch_add(1u, std::memory_order_relaxed) + 1u;
        bool widened_now = false;
        if (cp_id < ud->cp_widen_local.size() && ud->cp_widen_local[cp_id] < 64u) {
            const uint64_t bit = (1ULL << ud->cp_widen_local[cp_id]);
            const uint64_t prev = meta->widened_local_mask.fetch_or(bit, std::memory_order_acq_rel);
            if ((prev & bit) == 0ULL) {
                widened_now = true;
                meta->recompile_epoch.fetch_add(1u, std::memory_order_relaxed);
                detach_all_meta_units(meta);
            }
        }
        const uint64_t nc = meta->fn_native_calls.load(std::memory_order_relaxed);
        if (!widened_now && d >= 6u && uint64_t{d} * 4ULL > nc &&
            !meta->demoted.exchange(true, std::memory_order_acq_rel)) {
            if (meta->interp_vectorcall != nullptr) act->fn->vectorcall = meta->interp_vectorcall;
            record_cold_reject(V16_REJECT_EPOCH_THRASH_DEMOTED,
                               reinterpret_cast<PyCodeObject*>(act->fn->func_code));
            detach_all_meta_units(meta);
        }
    }

    prim::resume_host host{};
    host.ctx                 = &rctx;
    host.virt_handles        = rctx.vhandles;
    host.on_local_event      = &host_on_local_event;
    host.on_materialize_virt = &host_on_materialize_virt;
    host.on_release_span     = &host_on_release_span;
    host.on_lock_cs          = &host_on_lock_cs;
    host.on_unlock_cs        = &host_on_unlock_cs;
    host.on_host_prim        = &host_on_prim;
    host.on_return           = &host_on_return;
    host.on_unhandled_exc    = &host_on_unhandled_exc;

    PyThreadState* ts = PyThreadState_GetUnchecked();
    auto* co = reinterpret_cast<PyCodeObject*>(act->fn->func_code);
    prim::step_observer obs{&rctx, V16_STEP_LINE_CHANGE, {}, &obs_on_line_step};
    const prim::step_observer* obs_ptr = island::has_active_observation(ts, co) ? &obs : nullptr;

    const prim::resume_result rr =
        prim::resume_boxed(*ud->resume_g, cur, entry_cp, host, obs_ptr);
    record_deopt_event(rctx.steps, meta);
    if (rr.status == prim::resume_status::returned) {
        act->deopt_result = reinterpret_cast<PyObject*>(rr.obj_ref);
        return 0;
    }
    if (rr.status == prim::resume_status::aborted) (void)island::handle_pending_eval(ts);
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "deopt continuation aborted");
    return -1;
}

} // namespace v16::py
