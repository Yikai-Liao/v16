// SPDX-License-Identifier: MIT
// Sole Py_BUILD_CORE translation unit in V16 (D6).
// Isolates all <internal/pycore_*.h> dependencies behind v16::py::island.
#define PY_SSIZE_T_CLEAN
#if !defined(V16_PURE_PUBLIC_FALLBACK)
#define Py_BUILD_CORE // SOLE_CORE_ISLAND
#endif

#include "runtime/island.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <Python.h>
#include <frameobject.h>

#if !defined(V16_PURE_PUBLIC_FALLBACK)
#include <opcode_ids.h>
#include <structmember.h>
#include <internal/pycore_ceval.h>
#include <internal/pycore_code.h>
#include <internal/pycore_dict.h>
#include <internal/pycore_frame.h>
#include <internal/pycore_function.h>
#include <internal/pycore_instruments.h>
#include <internal/pycore_interp.h>
#include <internal/pycore_interpframe.h>
#include <internal/pycore_object.h>
#include <internal/pycore_opcode_utils.h>
#define NEED_OPCODE_METADATA
#include <internal/pycore_opcode_metadata.h>
#endif

namespace v16::py::island {
namespace {

/// Resolve CPython 3.15 LOAD_COMMON_CONSTANT entries via public C-API handles.
PyObject* load_common_constant_public(uint32_t idx) noexcept {
    switch (idx) {
        case 0u:  return Py_NewRef(PyExc_AssertionError);
        case 1u:  return Py_NewRef(PyExc_NotImplementedError);
        case 2u:  return Py_NewRef(reinterpret_cast<PyObject*>(&PyTuple_Type));
        case 3u:
        case 4u: {
            PyObject* b = PyEval_GetBuiltins();
            PyObject* fn = b ? PyDict_GetItemString(b, idx == 3u ? "all" : "any") : nullptr;
            if (fn == nullptr) {
                PyErr_SetString(PyExc_SystemError, "missing common builtin");
                return nullptr;
            }
            return Py_NewRef(fn);
        }
        case 5u:  return Py_NewRef(reinterpret_cast<PyObject*>(&PyList_Type));
        case 6u:  return Py_NewRef(reinterpret_cast<PyObject*>(&PySet_Type));
        case 7u:  return Py_NewRef(Py_None);
        case 8u:  return PyUnicode_FromStringAndSize("", 0);
        case 9u:  return Py_NewRef(Py_True);
        case 10u: return Py_NewRef(Py_False);
        case 11u: return PyLong_FromLong(-1);
        default:
            PyErr_SetString(PyExc_SystemError, "LOAD_COMMON_CONSTANT index out of range");
            return nullptr;
    }
}

#if !defined(V16_PURE_PUBLIC_FALLBACK)
/// Return cached unicode split-dict keys for an inline-values heap type, or nullptr.
PyDictKeysObject* unicode_inline_keys(PyTypeObject* tp) noexcept {
    constexpr unsigned long FLAGS = Py_TPFLAGS_INLINE_VALUES | Py_TPFLAGS_HEAPTYPE;
    if (tp == nullptr || (PyType_GetFlags(tp) & FLAGS) != FLAGS) return nullptr;
    PyDictKeysObject* dk = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
    return (dk != nullptr && DK_IS_UNICODE(dk)) ? dk : nullptr;
}
#endif

} // namespace

#if !defined(V16_PURE_PUBLIC_FALLBACK)

bool is_active() noexcept { return true; }

uint8_t deinstrument_opcode(uint8_t op) noexcept {
    const uint8_t d = _PyCode_Deinstrument(op);
    return d != 0u ? d : op;
}

uint8_t base_opcode(uint8_t op) noexcept {
    const uint8_t raw = deinstrument_opcode(op);
    const uint8_t d   = _PyOpcode_Deopt[raw];
    return d != 0u ? d : raw;
}

uint8_t inline_cache_units(uint8_t raw_op) noexcept {
    return _PyOpcode_Caches[base_opcode(raw_op)];
}

const uint16_t* direct_code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept {
    out_len = co ? Py_SIZE(co) : 0;
    return co ? reinterpret_cast<const uint16_t*>(_PyCode_CODE(co)) : nullptr;
}

void init_line_cursor(PyCodeObject* co, line_cursor& cur) noexcept {
    cur = line_cursor{};
    if (co == nullptr) return;
    static_assert(sizeof(PyCodeAddressRange) <= sizeof(cur.opaque));
    auto* lr = reinterpret_cast<PyCodeAddressRange*>(cur.opaque);
    _PyCode_InitAddressRange(co, lr);
    if (_PyLineTable_NextAddressRange(lr) != 0) {
        cur.valid = 1u;
        cur.ar_start = lr->ar_start;
        cur.ar_end = lr->ar_end;
        cur.ar_line = lr->ar_line;
    }
}

int32_t advance_line_cursor(line_cursor& cur, PyCodeObject*, int32_t byte_off,
                            int32_t fallback_line) noexcept {
    auto* lr = reinterpret_cast<PyCodeAddressRange*>(cur.opaque);
    while (cur.valid != 0u && cur.ar_end <= byte_off) {
        if (_PyLineTable_NextAddressRange(lr) != 0) {
            cur.ar_start = lr->ar_start;
            cur.ar_end = lr->ar_end;
            cur.ar_line = lr->ar_line;
        } else {
            cur.valid = 0u;
        }
    }
    return (cur.valid != 0u && cur.ar_start <= byte_off && cur.ar_line > 0)
        ? cur.ar_line : fallback_line;
}

attr_ic_info read_attr_ic(uint8_t raw_op, const uint16_t* cache_units) noexcept {
    if (cache_units == nullptr ||
        (raw_op != LOAD_ATTR_SLOT && raw_op != STORE_ATTR_SLOT &&
         raw_op != LOAD_ATTR_INSTANCE_VALUE && raw_op != STORE_ATTR_INSTANCE_VALUE)) {
        return {};
    }
    const auto* ac = reinterpret_cast<const _PyAttrCache*>(cache_units);
    uint32_t ver = 0u;
    std::memcpy(&ver, ac->version, 4u);
    if (ver == 0u) return {};
    return {true, raw_op == LOAD_ATTR_SLOT || raw_op == STORE_ATTR_SLOT,
            ver, static_cast<int32_t>(ac->index)};
}

method_ic_info read_method_ic(uint8_t raw_op, const uint16_t* cache_units) noexcept {
    if (cache_units == nullptr ||
        (raw_op != LOAD_ATTR_METHOD_WITH_VALUES && raw_op != LOAD_ATTR_METHOD_NO_DICT &&
         raw_op != LOAD_ATTR_METHOD_LAZY_DICT)) {
        return {};
    }
    const auto* mc = reinterpret_cast<const _PyLoadMethodCache*>(cache_units);
    uint32_t ver = 0u;
    PyObject* descr = nullptr;
    std::memcpy(&ver, mc->type_version, 4u);
    std::memcpy(&descr, mc->descr, sizeof(PyObject*));
    if (ver == 0u || descr == nullptr || !PyFunction_Check(descr)) return {};
    return {true, ver, reinterpret_cast<PyFunctionObject*>(descr)};
}

attr_layout_info resolve_type_attr(PyTypeObject* tp, PyObject* name) noexcept {
    if (tp == nullptr || name == nullptr || !PyUnicode_Check(name) ||
        tp->tp_getattro != PyObject_GenericGetAttr) {
        return {};
    }
    if (PyObject* descr = _PyType_LookupRef(tp, name)) {
        attr_layout_info out{};
        if (Py_TYPE(descr) == &PyMemberDescr_Type) {
            auto* md = reinterpret_cast<PyMemberDescrObject*>(descr);
            if (md->d_common.d_type != nullptr && PyType_IsSubtype(tp, md->d_common.d_type) &&
                md->d_member->type == Py_T_OBJECT_EX) {
                const bool wr = tp->tp_setattro == PyObject_GenericSetAttr &&
                                (md->d_member->flags & Py_READONLY) == 0;
                out = {true, true, wr, 0u, static_cast<int32_t>(md->d_member->offset)};
            }
        }
        Py_DECREF(descr);
        return out;
    }
    if (PyDictKeysObject* dk = unicode_inline_keys(tp)) {
        PyDictUnicodeEntry* e = DK_UNICODE_ENTRIES(dk);
        const Py_ssize_t lim = std::min<Py_ssize_t>(dk->dk_nentries, 255);
        for (Py_ssize_t i = 0; i < lim; ++i) {
            PyObject* k = e[i].me_key;
            if (k == name || (k != nullptr && PyUnicode_CheckExact(k) &&
                              PyUnicode_Compare(k, name) == 0)) {
                const auto off = static_cast<int32_t>(
                    tp->tp_basicsize + static_cast<Py_ssize_t>(offsetof(PyDictValues, values)) +
                    i * static_cast<Py_ssize_t>(sizeof(PyObject*)));
                return {true, false, tp->tp_setattro == PyObject_GenericSetAttr,
                        static_cast<uint16_t>(i), off};
            }
        }
    }
    return {};
}

PyObject* load_common_constant(uint32_t idx) noexcept {
    if (idx < NUM_COMMON_CONSTANTS) {
        if (PyInterpreterState* interp = PyInterpreterState_Get();
            interp != nullptr && interp->common_consts[idx] != nullptr) {
            return Py_NewRef(interp->common_consts[idx]);
        }
    }
    return load_common_constant_public(idx);
}

const uintptr_t* eval_breaker_address(PyThreadState* ts, uintptr_t& out_clean) noexcept {
    if (ts == nullptr) return out_clean = 0u, nullptr;
    out_clean = _Py_atomic_load_uintptr_relaxed(&ts->eval_breaker) &
                ~static_cast<uintptr_t>(_PY_EVAL_EVENTS_MASK);
    return &ts->eval_breaker;
}

int handle_pending_eval(PyThreadState* ts) noexcept {
    return ts ? _Py_HandlePending(ts) : PyErr_CheckSignals();
}

bool has_active_observation(PyThreadState* ts, PyCodeObject* co) noexcept {
    if (ts != nullptr && (ts->c_tracefunc != nullptr || ts->c_profilefunc != nullptr)) return true;
    if (ts != nullptr && ts->interp != nullptr) {
        for (uint8_t m : ts->interp->monitors.tools) if (m != 0u) return true;
    }
    if (co != nullptr && co->_co_monitoring != nullptr) {
        for (uint8_t m : co->_co_monitoring->active_monitors.tools) if (m != 0u) return true;
    }
    return false;
}

size_t collect_line_callbacks(PyThreadState* ts, PyCodeObject* co,
                              PyObject** out_cbs, size_t cap) noexcept {
    if (ts == nullptr || ts->interp == nullptr || out_cbs == nullptr || cap == 0u) return 0u;
    uint8_t mask = ts->interp->monitors.tools[PY_MONITORING_EVENT_LINE];
    if (co != nullptr && co->_co_monitoring != nullptr)
        mask |= co->_co_monitoring->active_monitors.tools[PY_MONITORING_EVENT_LINE];
    size_t n = 0u;
    for (int tid = 0; tid < PY_MONITORING_SYS_PROFILE_ID && n < cap; ++tid) {
        if (((mask >> tid) & 1u) == 0u) continue;
        PyObject* cb = ts->interp->monitoring_callables[tid][PY_MONITORING_EVENT_LINE];
        if (cb != nullptr && cb != Py_None && PyCallable_Check(cb)) out_cbs[n++] = Py_NewRef(cb);
    }
    return n;
}

PyObject* load_inline_dict_value(PyObject* obj, PyTypeObject* tp, uint16_t slot_idx) noexcept {
    if (obj == nullptr || tp == nullptr || !(tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) ||
        _PyObject_GetManagedDict(obj) != nullptr) {
        return nullptr;
    }
    PyDictValues* dv = _PyObject_InlineValues(obj);
#if defined(Py_GIL_DISABLED)
    if (dv == nullptr || !_Py_atomic_load_uint8_relaxed(&dv->valid) || slot_idx >= dv->capacity)
        return nullptr;
    PyObject** slot = &dv->values[slot_idx];
    if (auto* cand = static_cast<PyObject*>(_Py_atomic_load_ptr_relaxed(slot));
        cand != nullptr && _Py_TryIncrefCompare(slot, cand)) {
        return cand;
    }
    PyObject* res = nullptr;
    Py_BEGIN_CRITICAL_SECTION(obj);
    if (_PyObject_GetManagedDict(obj) == nullptr && dv->valid && slot_idx < dv->capacity &&
        dv->values[slot_idx] != nullptr) {
        res = Py_NewRef(dv->values[slot_idx]);
    }
    Py_END_CRITICAL_SECTION();
    return res;
#else
    return (dv != nullptr && dv->valid && slot_idx < dv->capacity && dv->values[slot_idx])
        ? Py_NewRef(dv->values[slot_idx]) : nullptr;
#endif
}

bool store_inline_dict_value(PyObject* obj, PyTypeObject* tp,
                             uint16_t slot_idx, PyObject* val) noexcept {
    if (obj == nullptr || tp == nullptr || val == nullptr ||
        !(tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) || tp->tp_setattro != PyObject_GenericSetAttr ||
        _PyObject_GetManagedDict(obj) != nullptr) {
        return false;
    }
    PyDictValues* dv = _PyObject_InlineValues(obj);
#if defined(Py_GIL_DISABLED)
    PyObject* old = nullptr;
    bool ok = false;
    Py_BEGIN_CRITICAL_SECTION(obj);
    if (_PyObject_GetManagedDict(obj) == nullptr && dv != nullptr && dv->valid &&
        slot_idx < dv->capacity) {
        old = static_cast<PyObject*>(_Py_atomic_load_ptr_relaxed(&dv->values[slot_idx]));
        _Py_atomic_store_ptr_release(&dv->values[slot_idx], Py_NewRef(val));
        if (old == nullptr) _PyDictValues_AddToInsertionOrder(dv, slot_idx);
        ok = true;
    }
    Py_END_CRITICAL_SECTION();
    Py_XDECREF(old);
    return ok;
#else
    if (dv == nullptr || !dv->valid || slot_idx >= dv->capacity) return false;
    PyObject* old = std::exchange(dv->values[slot_idx], Py_NewRef(val));
    if (old != nullptr) Py_DECREF(old);
    else _PyDictValues_AddToInsertionOrder(dv, slot_idx);
    return true;
#endif
}

PyObject* alloc_inline_instance(PyTypeObject* tp, PyObject* const* field_names,
                                PyObject* const* field_vals, size_t n_fields) noexcept {
    if (tp == nullptr) return nullptr;
    if (tp->tp_alloc == PyType_GenericAlloc && tp->tp_new == PyBaseObject_Type.tp_new &&
        field_names != nullptr && field_vals != nullptr) {
        PyObject* obj = tp->tp_alloc(tp, 0);
        if (obj == nullptr) return nullptr;
        bool ok = true;
        for (size_t i = 0; i < n_fields && ok; ++i) {
            if (field_vals[i] == nullptr) { ok = false; break; }
            const attr_layout_info al = resolve_type_attr(tp, field_names[i]);
            if (al.found && al.can_store && al.is_slot) {
                auto* sp = reinterpret_cast<PyObject**>(
                    reinterpret_cast<char*>(obj) + al.byte_offset);
                Py_XSETREF(*sp, Py_NewRef(field_vals[i]));
            } else if (al.found && al.can_store) {
                ok = store_inline_dict_value(obj, tp, al.slot_idx, field_vals[i]);
            } else {
                ok = PyObject_SetAttr(obj, field_names[i], field_vals[i]) == 0;
            }
        }
        if (ok) return obj;
        PyErr_Clear();
        Py_DECREF(obj);
    }
    return PyObject_Vectorcall(reinterpret_cast<PyObject*>(tp), field_vals, n_fields, nullptr);
}

vectorcallfunc stock_vectorcall_ptr() noexcept { return &_PyFunction_Vectorcall; }

void sync_frame_locals(PyFrameObject* frame, PyFunctionObject* func,
                       PyObject* const* locals_arr, size_t n_locals) noexcept {
    if (frame == nullptr || frame->f_frame == nullptr || func == nullptr) return;
    auto* co = reinterpret_cast<PyCodeObject*>(func->func_code);
    _PyInterpreterFrame* iframe = frame->f_frame;
    const auto nplus = static_cast<size_t>(co->co_nlocalsplus);
    const auto* kinds = (co->co_localspluskinds && PyBytes_Check(co->co_localspluskinds))
        ? reinterpret_cast<const uint8_t*>(PyBytes_AS_STRING(co->co_localspluskinds)) : nullptr;
    const int free_base = co->co_nlocalsplus - co->co_nfreevars;
    for (size_t i = 0; i < nplus; ++i) {
        const uint8_t kind = kinds ? kinds[i] : uint8_t{CO_FAST_LOCAL};
        PyObject* val = (locals_arr != nullptr && i < n_locals) ? locals_arr[i] : nullptr;
        if (val == nullptr && (kind & CO_FAST_FREE) != 0u && func->func_closure != nullptr &&
            PyTuple_Check(func->func_closure)) {
            const int fidx = static_cast<int>(i) - free_base;
            if (fidx >= 0 && fidx < PyTuple_GET_SIZE(func->func_closure))
                val = PyTuple_GET_ITEM(func->func_closure, fidx);
        }
        if (val == nullptr) continue;
        PyObject* ref = ((kind & (CO_FAST_CELL | CO_FAST_FREE)) != 0u && !PyCell_Check(val))
            ? PyCell_New(val) : Py_NewRef(val);
        if (ref == nullptr) { PyErr_Clear(); continue; }
        if (!PyStackRef_IsNull(iframe->localsplus[i])) PyStackRef_CLOSE(iframe->localsplus[i]);
        iframe->localsplus[i] = PyStackRef_FromPyObjectSteal(ref);
    }
}

void sync_frame_offset(PyFrameObject* frame, PyCodeObject* co, int lasti_bytes) noexcept {
    if (frame == nullptr || frame->f_frame == nullptr || co == nullptr) return;
    const Py_ssize_t len = Py_SIZE(co);
    const Py_ssize_t idx = std::clamp<Py_ssize_t>(
        lasti_bytes >= 0 ? lasti_bytes / static_cast<int>(sizeof(_Py_CODEUNIT)) : 0,
        0, std::max<Py_ssize_t>(len - 1, 0));
    frame->f_frame->instr_ptr = _PyCode_CODE(co) + idx;
}

#else // V16_PURE_PUBLIC_FALLBACK

bool is_active() noexcept { return false; }
uint8_t deinstrument_opcode(uint8_t op) noexcept { return op; }
uint8_t base_opcode(uint8_t op) noexcept { return op; }
uint8_t inline_cache_units(uint8_t) noexcept { return 0u; }
const uint16_t* direct_code_units(PyCodeObject*, Py_ssize_t& out_len) noexcept {
    return out_len = 0, nullptr;
}
void init_line_cursor(PyCodeObject*, line_cursor& cur) noexcept { cur = line_cursor{}; }
int32_t advance_line_cursor(line_cursor&, PyCodeObject* co, int32_t byte_off,
                            int32_t fallback_line) noexcept {
    const int ln = co ? PyCode_Addr2Line(co, byte_off) : -1;
    return ln > 0 ? ln : fallback_line;
}
attr_ic_info read_attr_ic(uint8_t, const uint16_t*) noexcept { return {}; }
method_ic_info read_method_ic(uint8_t, const uint16_t*) noexcept { return {}; }
attr_layout_info resolve_type_attr(PyTypeObject*, PyObject*) noexcept { return {}; }
PyObject* load_common_constant(uint32_t idx) noexcept { return load_common_constant_public(idx); }
const uintptr_t* eval_breaker_address(PyThreadState*, uintptr_t& out_clean) noexcept {
    return out_clean = 0u, nullptr;
}
int handle_pending_eval(PyThreadState*) noexcept { return PyErr_CheckSignals(); }
bool has_active_observation(PyThreadState* ts, PyCodeObject*) noexcept {
    return ts != nullptr && (ts->c_tracefunc != nullptr || ts->c_profilefunc != nullptr);
}
size_t collect_line_callbacks(PyThreadState*, PyCodeObject*, PyObject**, size_t) noexcept {
    return 0u;
}
PyObject* load_inline_dict_value(PyObject*, PyTypeObject*, uint16_t) noexcept { return nullptr; }
bool store_inline_dict_value(PyObject*, PyTypeObject*, uint16_t, PyObject*) noexcept {
    return false;
}
PyObject* alloc_inline_instance(PyTypeObject* tp, PyObject* const*,
                                PyObject* const* field_vals, size_t n_fields) noexcept {
    return tp ? PyObject_Vectorcall(reinterpret_cast<PyObject*>(tp), field_vals, n_fields, nullptr)
              : nullptr;
}
vectorcallfunc stock_vectorcall_ptr() noexcept {
    PyObject* m = PyImport_ImportModule("os.path");
    if (m == nullptr) return PyErr_Clear(), nullptr;
    PyObject* f = PyObject_GetAttrString(m, "join");
    const vectorcallfunc vc = (f != nullptr && PyFunction_Check(f))
        ? reinterpret_cast<PyFunctionObject*>(f)->vectorcall : nullptr;
    Py_XDECREF(f);
    Py_DECREF(m);
    PyErr_Clear();
    return vc;
}
void sync_frame_locals(PyFrameObject*, PyFunctionObject*, PyObject* const*, size_t) noexcept {}
void sync_frame_offset(PyFrameObject*, PyCodeObject*, int) noexcept {}

#endif

PyObject* lookup_special_method(PyObject* obj, int special_idx) noexcept {
    if (obj == nullptr || special_idx < 0 || special_idx > 3) {
        PyErr_SetString(PyExc_SystemError, "invalid LOAD_SPECIAL operand");
        return nullptr;
    }
    static constexpr const char* NAMES[4] = {"__enter__", "__exit__", "__aenter__", "__aexit__"};
    PyTypeObject* tp = Py_TYPE(obj);
#if !defined(V16_PURE_PUBLIC_FALLBACK)
    PyObject* nm = PyUnicode_InternFromString(NAMES[special_idx]);
    if (nm == nullptr) return nullptr;
    PyObject* descr = _PyType_LookupRef(tp, nm);
    if (descr == nullptr) {
        PyErr_Format(PyExc_TypeError,
                     "'%.200s' object does not support the%s context manager protocol "
                     "(missed %U method)",
                     tp->tp_name, special_idx >= 2 ? " asynchronous" : "", nm);
        Py_DECREF(nm);
        return nullptr;
    }
    Py_DECREF(nm);
#else
    PyObject* descr = PyObject_GetAttrString(reinterpret_cast<PyObject*>(tp), NAMES[special_idx]);
    if (descr == nullptr) return nullptr;
#endif
    if (descrgetfunc f = Py_TYPE(descr)->tp_descr_get) {
        PyObject* bound = f(descr, obj, reinterpret_cast<PyObject*>(tp));
        Py_DECREF(descr);
        return bound;
    }
    return descr;
}

bool attach_frame_traceback(PyFunctionObject* func, int lasti_bytes,
                            PyObject* const* locals_arr, size_t n_locals) noexcept {
    if (func == nullptr || !PyFunction_Check(func)) return false;
    PyThreadState* ts = PyThreadState_GetUnchecked();
    PyObject* active_exc = PyErr_GetRaisedException();
    if (ts == nullptr || active_exc == nullptr) {
        if (active_exc != nullptr) PyErr_SetRaisedException(active_exc);
        return false;
    }
    auto* co = reinterpret_cast<PyCodeObject*>(PyFunction_GetCode(reinterpret_cast<PyObject*>(func)));
    PyFrameObject* frame = PyFrame_New(
        ts, co, PyFunction_GetGlobals(reinterpret_cast<PyObject*>(func)), nullptr);
    if (frame == nullptr) {
        PyErr_Clear();
        PyErr_SetRaisedException(active_exc);
        return false;
    }
#if !defined(V16_PURE_PUBLIC_FALLBACK)
    sync_frame_locals(frame, func, locals_arr, n_locals);
    sync_frame_offset(frame, co, lasti_bytes);
#else
    (void)lasti_bytes;
    PyObject* floc = PyObject_GetAttrString(reinterpret_cast<PyObject*>(frame), "f_locals");
    PyObject* names = PyObject_GetAttrString(reinterpret_cast<PyObject*>(co), "co_varnames");
    if (floc != nullptr && names != nullptr && PyTuple_Check(names) && locals_arr != nullptr) {
        const size_t lim = std::min<size_t>(n_locals, PyTuple_GET_SIZE(names));
        for (size_t i = 0; i < lim; ++i) {
            if (locals_arr[i] == nullptr) continue;
            PyObject* v = PyCell_Check(locals_arr[i]) ? PyCell_GET(locals_arr[i]) : locals_arr[i];
            if (v != nullptr && PyObject_SetItem(floc, PyTuple_GET_ITEM(names, i), v) < 0)
                PyErr_Clear();
        }
    } else {
        PyErr_Clear();
    }
    Py_XDECREF(names);
    Py_XDECREF(floc);
#endif
    PyErr_SetRaisedException(active_exc);
    const int tb_rc = PyTraceBack_Here(frame);
    Py_DECREF(frame);
    return tb_rc == 0;
}

} // namespace v16::py::island
