// SPDX-License-Identifier: MIT
// SOLE `Py_BUILD_CORE` translation unit in V16.
// All `<internal/pycore_*.h>` dependencies and ABI `static_assert`s are quarantined here.
#define PY_SSIZE_T_CLEAN
#if !defined(V16_PURE_PUBLIC_FALLBACK)
#define Py_BUILD_CORE   // SOLE_CORE_ISLAND
#endif

#include "runtime/island.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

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
    case 0u: return Py_NewRef(PyExc_AssertionError);
    case 1u: return Py_NewRef(PyExc_NotImplementedError);
    case 2u: return Py_NewRef(reinterpret_cast<PyObject*>(&PyTuple_Type));
    case 3u:
    case 4u: {
        PyObject* builtins = PyEval_GetBuiltins();
        if (builtins == nullptr) {
            PyErr_SetString(PyExc_SystemError, "missing builtins dict");
            return nullptr;
        }
        PyObject* fn = PyDict_GetItemString(builtins, idx == 3u ? "all" : "any");
        if (fn == nullptr) {
            PyErr_SetString(PyExc_SystemError, "missing common builtin");
            return nullptr;
        }
        return Py_NewRef(fn);
    }
    case 5u: return Py_NewRef(reinterpret_cast<PyObject*>(&PyList_Type));
    case 6u: return Py_NewRef(reinterpret_cast<PyObject*>(&PySet_Type));
    case 7u: return Py_NewRef(Py_None);
    case 8u: return PyUnicode_FromStringAndSize("", 0);
    case 9u: return Py_NewRef(Py_True);
    case 10u: return Py_NewRef(Py_False);
    case 11u: return PyLong_FromLong(-1);
    default:
        PyErr_SetString(PyExc_SystemError, "LOAD_COMMON_CONSTANT index out of range");
        return nullptr;
    }
}

}   // namespace

#if !defined(V16_PURE_PUBLIC_FALLBACK)

bool is_active() noexcept { return true; }

bool is_gil_enabled_runtime() noexcept {
#ifdef Py_GIL_DISABLED
    return _PyEval_IsGILEnabled(PyThreadState_GET()) != 0;
#else
    return true;
#endif
}

uint8_t deinstrument_opcode(uint8_t op) noexcept {
    const uint8_t u = _PyCode_Deinstrument(op);
    return u != 0u ? u : op;
}

uint8_t base_opcode(uint8_t op) noexcept {
    const uint8_t raw = deinstrument_opcode(op);
    const uint8_t d   = _PyOpcode_Deopt[raw];
    return d != 0u ? d : raw;
}

uint8_t inline_cache_units(uint8_t raw_op) noexcept {
    const uint8_t raw = deinstrument_opcode(raw_op);
    return std::max(_PyOpcode_Caches[raw], _PyOpcode_Caches[base_opcode(raw)]);
}

const uint16_t* direct_code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept {
    if (co == nullptr) {
        out_len = 0;
        return nullptr;
    }
    out_len = Py_SIZE(co);
    return reinterpret_cast<const uint16_t*>(_PyCode_CODE(co));
}

PyObject* load_common_constant(uint32_t idx) noexcept {
    if (idx < NUM_COMMON_CONSTANTS) {
        PyInterpreterState* interp = PyInterpreterState_Get();
        if (interp != nullptr && interp->common_consts[idx] != nullptr)
            return Py_NewRef(interp->common_consts[idx]);
    }
    return load_common_constant_public(idx);
}

const uintptr_t* eval_breaker_address(PyThreadState* ts, uintptr_t& out_clean) noexcept {
    if (ts == nullptr) {
        out_clean = 0u;
        return nullptr;
    }
    const uintptr_t cur = _Py_atomic_load_uintptr_relaxed(&ts->eval_breaker);
    out_clean           = cur & ~static_cast<uintptr_t>(_PY_EVAL_EVENTS_MASK);
    return &ts->eval_breaker;
}

int handle_pending_eval(PyThreadState* ts) noexcept {
    return (ts != nullptr) ? _Py_HandlePending(ts) : PyErr_CheckSignals();
}

bool has_active_observation(PyThreadState* ts, PyCodeObject* co) noexcept {
    if (ts != nullptr && (ts->c_tracefunc != nullptr || ts->c_profilefunc != nullptr)) return true;
    if (ts != nullptr && ts->interp != nullptr) {
        const auto& gm = ts->interp->monitors;
        for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i)
            if (gm.tools[i] != 0u) return true;
    }
    if (co != nullptr && co->_co_monitoring != nullptr) {
        const auto& am = co->_co_monitoring->active_monitors;
        for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i)
            if (am.tools[i] != 0u) return true;
    }
    return false;
}

PyObject* load_inline_dict_value(PyObject* obj, PyTypeObject* tp, uint16_t slot_idx) noexcept {
    if (obj == nullptr || tp == nullptr || !(tp->tp_flags & Py_TPFLAGS_INLINE_VALUES)
        || _PyObject_GetManagedDict(obj) != nullptr) {
        return nullptr;
    }
#if defined(Py_GIL_DISABLED)
    PyDictValues* dv = _PyObject_InlineValues(obj);
    if (dv == nullptr || !_Py_atomic_load_uint8_relaxed(&dv->valid) || slot_idx >= dv->capacity)
        return nullptr;
    PyObject** slot = &dv->values[slot_idx];
    auto*      cand = static_cast<PyObject*>(_Py_atomic_load_ptr_relaxed(slot));
    if (cand != nullptr && _Py_TryIncrefCompare(slot, cand)) return cand;
    PyObject* locked_res = nullptr;
    Py_BEGIN_CRITICAL_SECTION(obj);
    if (_PyObject_GetManagedDict(obj) == nullptr && dv->valid && slot_idx < dv->capacity
        && dv->values[slot_idx] != nullptr) {
        locked_res = Py_NewRef(dv->values[slot_idx]);
    }
    Py_END_CRITICAL_SECTION();
    return locked_res;
#else
    PyDictValues* dv = _PyObject_InlineValues(obj);
    if (dv == nullptr || !dv->valid || slot_idx >= dv->capacity || dv->values[slot_idx] == nullptr)
        return nullptr;
    return Py_NewRef(dv->values[slot_idx]);
#endif
}

bool attach_frame_traceback(
    PyFunctionObject* func, int lasti_bytes, PyObject* const* locals_arr, size_t n_locals
) noexcept {
    if (func == nullptr || !PyFunction_Check(func)) return false;
    PyThreadState* ts         = PyThreadState_GetUnchecked();
    PyObject*      active_exc = PyErr_GetRaisedException();
    if (ts == nullptr || active_exc == nullptr) {
        if (active_exc != nullptr) PyErr_SetRaisedException(active_exc);
        return false;
    }
    auto*          co      = reinterpret_cast<PyCodeObject*>(func->func_code);
    auto*          globals = func->func_globals;
    PyFrameObject* frame   = PyFrame_New(ts, co, globals, nullptr);
    if (frame == nullptr) {
        PyErr_Clear();
        PyErr_SetRaisedException(active_exc);
        return false;
    }
    _PyInterpreterFrame* iframe = frame->f_frame;
    const auto           nplus  = static_cast<size_t>(co->co_nlocalsplus);
    const auto*          kinds
        = (co->co_localspluskinds != nullptr && PyBytes_Check(co->co_localspluskinds)) ?
              reinterpret_cast<const uint8_t*>(PyBytes_AS_STRING(co->co_localspluskinds)) :
              nullptr;
    const int free_base = co->co_nlocalsplus - co->co_nfreevars;
    for (size_t i = 0; i < nplus; ++i) {
        const uint8_t kind = (kinds != nullptr) ? kinds[i] : uint8_t{CO_FAST_LOCAL};
        PyObject*     val  = (locals_arr != nullptr && i < n_locals) ? locals_arr[i] : nullptr;
        if (val == nullptr && (kind & CO_FAST_FREE) != 0u && func->func_closure != nullptr
            && PyTuple_Check(func->func_closure)) {
            const int fidx = static_cast<int>(i) - free_base;
            if (fidx >= 0 && fidx < PyTuple_GET_SIZE(func->func_closure))
                val = PyTuple_GET_ITEM(func->func_closure, fidx);
        }
        if (val == nullptr) continue;
        if ((kind & (CO_FAST_CELL | CO_FAST_FREE)) != 0u && !PyCell_Check(val)) {
            PyObject* cell = PyCell_New(val);
            if (cell != nullptr) {
                if (!PyStackRef_IsNull(iframe->localsplus[i]))
                    PyStackRef_CLOSE(iframe->localsplus[i]);
                iframe->localsplus[i] = PyStackRef_FromPyObjectNew(cell);
                Py_DECREF(cell);
            } else {
                PyErr_Clear();
            }
        } else {
            if (!PyStackRef_IsNull(iframe->localsplus[i])) PyStackRef_CLOSE(iframe->localsplus[i]);
            iframe->localsplus[i] = PyStackRef_FromPyObjectNew(val);
        }
    }
    const Py_ssize_t code_len = Py_SIZE(co);
    Py_ssize_t u_idx = (lasti_bytes >= 0) ? static_cast<Py_ssize_t>(lasti_bytes)
                                                / static_cast<Py_ssize_t>(sizeof(_Py_CODEUNIT)) :
                                            0;
    if (u_idx >= code_len) u_idx = (code_len > 0) ? (code_len - 1) : 0;
    iframe->instr_ptr = _PyCode_CODE(co) + u_idx;

    PyErr_SetRaisedException(active_exc);
    const int tb_rc = PyTraceBack_Here(frame);
    Py_DECREF(frame);
    return tb_rc == 0;
}

#else   // V16_PURE_PUBLIC_FALLBACK

bool is_active() noexcept { return false; }

bool is_gil_enabled_runtime() noexcept {
#ifdef Py_GIL_DISABLED
    PyObject* gil_enabled = PySys_GetObject("_is_gil_enabled");
    if (gil_enabled == nullptr) return true;
    PyObject* result = PyObject_CallNoArgs(gil_enabled);
    if (result == nullptr) {
        PyErr_Clear();
        return true;
    }
    const int enabled = PyObject_IsTrue(result);
    Py_DECREF(result);
    if (enabled < 0) {
        PyErr_Clear();
        return true;
    }
    return enabled != 0;
#else
    return true;
#endif
}

uint8_t deinstrument_opcode(uint8_t op) noexcept { return op; }

uint8_t base_opcode(uint8_t op) noexcept { return op; }

uint8_t inline_cache_units(uint8_t) noexcept { return 0u; }

const uint16_t* direct_code_units(PyCodeObject*, Py_ssize_t& out_len) noexcept {
    out_len = 0;
    return nullptr;
}

PyObject* load_common_constant(uint32_t idx) noexcept { return load_common_constant_public(idx); }

const uintptr_t* eval_breaker_address(PyThreadState*, uintptr_t& out_clean) noexcept {
    out_clean = 0u;
    return nullptr;
}

int handle_pending_eval(PyThreadState*) noexcept { return PyErr_CheckSignals(); }

bool has_active_observation(PyThreadState* ts, PyCodeObject*) noexcept {
    return ts != nullptr && (ts->c_tracefunc != nullptr || ts->c_profilefunc != nullptr);
}

PyObject* load_inline_dict_value(PyObject*, PyTypeObject*, uint16_t) noexcept { return nullptr; }

bool attach_frame_traceback(
    PyFunctionObject* func, int, PyObject* const* locals_arr, size_t n_locals
) noexcept {
    if (func == nullptr || !PyFunction_Check(func)) return false;
    PyThreadState* ts         = PyThreadState_GetUnchecked();
    PyObject*      active_exc = PyErr_GetRaisedException();
    if (ts == nullptr || active_exc == nullptr) {
        if (active_exc != nullptr) PyErr_SetRaisedException(active_exc);
        return false;
    }
    PyObject*      raw_co  = PyFunction_GetCode(reinterpret_cast<PyObject*>(func));
    auto*          co      = reinterpret_cast<PyCodeObject*>(raw_co);
    PyObject*      globals = PyFunction_GetGlobals(reinterpret_cast<PyObject*>(func));
    PyFrameObject* frame   = PyFrame_New(ts, co, globals, nullptr);
    if (frame == nullptr) {
        PyErr_Clear();
        PyErr_SetRaisedException(active_exc);
        return false;
    }
    PyObject* floc     = PyObject_GetAttrString(reinterpret_cast<PyObject*>(frame), "f_locals");
    PyObject* varnames = PyObject_GetAttrString(reinterpret_cast<PyObject*>(co), "co_varnames");
    if (floc != nullptr && varnames != nullptr && PyTuple_Check(varnames)
        && locals_arr != nullptr) {
        const auto   vn_cnt = static_cast<size_t>(PyTuple_GET_SIZE(varnames));
        const size_t lim    = n_locals < vn_cnt ? n_locals : vn_cnt;
        for (size_t i = 0; i < lim; ++i) {
            if (locals_arr[i] == nullptr) continue;
            PyObject* val = PyCell_Check(locals_arr[i]) ? PyCell_GET(locals_arr[i]) : locals_arr[i];
            if (val != nullptr && PyObject_SetItem(floc, PyTuple_GET_ITEM(varnames, i), val) < 0)
                PyErr_Clear();
        }
    } else {
        PyErr_Clear();
    }
    Py_XDECREF(varnames);
    Py_XDECREF(floc);
    PyErr_SetRaisedException(active_exc);
    const int tb_rc = PyTraceBack_Here(frame);
    Py_DECREF(frame);
    return tb_rc == 0;
}

#endif   // !defined(V16_PURE_PUBLIC_FALLBACK)

}   // namespace v16::py::island

